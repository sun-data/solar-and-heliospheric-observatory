from typing import Callable, Iterator, Literal, Sequence
import typing
import contextlib
import io
import os
import pathlib
import tarfile
import warnings
import dataclasses
import numpy as np
import scipy.ndimage
import matplotlib.axes
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import astropy.units as u
import astropy.time
import astropy.io.fits
import astropy.visualization
import named_arrays as na
from ._data import urls, download

__all__ = [
    "SpectrographObservation",
]

_dispersion_split = 0.03
"""
The size of a column of the detector, in angstroms, above which ``CDELT1``
is taken to be per angstrom of the first order.

A column of either detector is about 0.042 to 0.045 angstrom of the first
order and half that of the second, and a file gives ``CDELT1`` in the order
of the line at its reference wavelength, ``CRVAL1``, which may be either.
"""

_message_ascii = "non-ASCII characters are present in the FITS file header"
"""
The start of the warning which :mod:`astropy.io.fits` gives for the headers
of many level-1 files of SUMER, whose names of scientists have letters
outside of ASCII, and which says nothing about the data.
"""

_gap_max = 2
"""
The most columns without data which are bridged inside a run of read-out
columns.

A dead column of the detector holds no data, and splitting the run there
would lose the columns beyond it.
"""

_tolerance_window = 0.5
"""
How far apart, in columns, the middles of one window may be in two exposures
for them to be loaded together.

The level-1 files correct the geometry of each exposure on its own,
so the wavelength scale of a window moves a little from one exposure to the
next.
"""

_tolerance_dispersion = 1e-3
"""
How far apart, relative to it, the size of a column of one window may be in
two exposures for them to be loaded together.
"""

_tolerance_roll = 1
"""
How far, in degrees, the roll of the instrument in one exposure may be from
the mean roll of the exposures for them to be loaded together.

The roll drifts by up to about a tenth of a degree in a day,
and by a few tenths of a degree over the weeks of a campaign,
but it was 119 degrees on 1999 February 27.
"""

_tolerance_timedelta = 1e-3
"""
How far apart, relative to it, an exposure time may be from the one asked for
to be kept, since the files give, for example, 100.01 s for some exposures of
a sequence of 100 s.
"""

_velocity_search = u.Quantity(100, u.km / u.s)
"""
How far from the wavelength of the line the brightest part of the mean
profile is looked for by default, when the line is zeroed on its mean position.

The wavelength scale of most files is right to within a few columns of the
detector, tens of kilometers per second,
and the limit keeps a brighter line which shares the window,
such as N V 1242.8 angstroms, 18 columns from Fe XII 1242.0 angstroms,
from being taken for the line.
"""

_velocity_centroid = u.Quantity(100, u.km / u.s)
"""
How far on either side of the brightest part of the mean profile the
centroid of the line is found, when the line is zeroed on its mean position.
"""

_response_min = 0.1
"""
The least fraction of a tilt, drift, or trend which the centroids within the
band of :meth:`SpectrographObservation.remove_tilt`,
:meth:`SpectrographObservation.remove_drift`, or
:meth:`SpectrographObservation.remove_trend` must measure for the search of
it to go on.

The centroids of a line measure about a third of a tilt or more;
those of a band with no line in it hardly respond.
"""

_response_max = 2
"""
The largest fraction of a tilt, drift, or trend which the centroids within the
band of :meth:`SpectrographObservation.remove_tilt`,
:meth:`SpectrographObservation.remove_drift`, or
:meth:`SpectrographObservation.remove_trend` may measure for the search of
it to go on.
"""

_num_sinusoid = 5
"""
The least number of exposures whose centroids
:meth:`SpectrographObservation.remove_drift` needs,
one more than the straight line and the sinusoid it fits.
"""

_num_block = 8
"""
The number of runs of exposures, and of rows of the slit, into which
:meth:`SpectrographObservation.remove_tilt` and
:meth:`SpectrographObservation.remove_trend` divide the spectra,
fitting a plane to the median centroid of each block.

In the 24 passes of the quiet Sun, coronal holes and filaments on the disk
which last half an hour or more, the trend measured on one half of the slit
agrees with the trend measured on the other about equally well for 5 to 10
runs, and worse for 12 or more,
and the tilt measured on one half of the pass agrees best with the tilt
measured on the other for 8.
"""

_unit_radiance = u.W / (u.sr * u.m**2 * u.AA)
"""The unit of the level-1 radiances, which the files call ``W/sr/m^2/Angstroem``."""

_units_level1 = "W/sr/m^2/Angstroem"
"""How the level-1 files name the unit of their radiances, :data:`_unit_radiance`."""

# named-arrays takes the names of axes where numpy takes numbers,
# which the annotations of numpy do not allow.
_nanmean = typing.cast(Callable[..., na.ScalarArray], np.nanmean)
_nanpercentile = typing.cast(Callable[..., na.ScalarArray], np.nanpercentile)
_diff = typing.cast(Callable[..., na.ScalarArray], np.diff)
_where = typing.cast(Callable[..., na.ScalarArray], np.where)


@dataclasses.dataclass(frozen=True)
class _Window:
    """Where one spectral window lies on the detector, and its wavelengths."""

    start: int
    """The first column of the window in the image, counting from zero."""

    num: int
    """The number of columns of the window."""

    wavelength: float
    """The wavelength of the middle of the first column, in angstroms."""

    dispersion: float
    """The size of a column in wavelength, in angstroms."""

    @property
    def middle(self) -> float:
        """The wavelength of the middle of the window, in angstroms."""
        return self.wavelength + (self.num - 1) / 2 * self.dispersion

    def column(self, wavelength: float) -> int:
        """
        The column of the image which holds a wavelength.

        Parameters
        ----------
        wavelength
            The wavelength, in angstroms.
        """
        return self.start + int(
            np.rint((wavelength - self.wavelength) / self.dispersion)
        )


@dataclasses.dataclass
class _Exposure:
    """What is kept of one exposure while a sequence is loaded."""

    time: astropy.time.Time
    """The start of the exposure."""

    header: astropy.io.fits.Header
    """The primary header of the exposure."""

    window: _Window
    """The window which holds the line."""

    extent: None | tuple[int, int]
    """
    The first column, and the one after the last, of the run of read-out
    columns around the line, counted from the start of the window,
    or :obj:`None` if the line was not read out.
    """

    radiance: None | np.ndarray
    """
    The radiance of the columns of :attr:`extent`, along the slit and in
    wavelength, NaN in the columns which hold no data.
    """


def _members(path: str | os.PathLike) -> Iterator[bytes]:
    """
    The FITS files of the exposures in one level-1 file of SUMER,
    which is a gzipped tar archive of them.

    Parameters
    ----------
    path
        The level-1 file.
    """
    with tarfile.open(path, "r:gz") as tar:
        for member in tar:
            if not member.name.endswith(".fits"):
                continue
            content = tar.extractfile(member)
            if content is not None:
                yield content.read()


def _number(header: astropy.io.fits.Header, key: str, default: float = 0) -> float:
    """
    The value of a numeric card of a header.

    Parameters
    ----------
    header
        The header.
    key
        The keyword of the card.
    default
        The value if the header has no such card.
    """
    return float(typing.cast(float, header.get(key, default)))


def _text(header: astropy.io.fits.Header, key: str, default: str = "") -> str:
    """
    The value of a text card of a header, without its trailing spaces.

    Parameters
    ----------
    header
        The header.
    key
        The keyword of the card.
    default
        The value if the header has no such card.
    """
    return str(typing.cast(str, header.get(key, default))).strip()


def _window_spanning(
    column: int,
    reference: float,
    minimum: float,
    maximum: float,
    dispersion_first: float,
    order: int,
) -> _Window:
    """
    A window from its limits and its reference wavelength and column,
    with its wavelengths in the order of the line it is loaded for.

    The limits are the reference wavelength less and more half the width of
    the window, rounded down to whole columns,
    so the lower limit is the middle of the first column,
    and the upper one is the middle of the last column of a window with an
    odd number of columns but of the column after it otherwise.
    The window is taken to end before the upper limit,
    so that images of one window and images of several,
    which one sequence can mix, give it the same number of columns.

    Parameters
    ----------
    column
        The column of the reference wavelength, counting from zero.
    reference
        The reference wavelength, in angstroms of the first order,
        that is, its place on the detector.
    minimum
        The lower limit of the window, in angstroms of the first order.
    maximum
        The upper limit of the window, in angstroms of the first order.
    dispersion_first
        The size of a column, in angstroms of the first order.
    order
        The diffraction order of the line.
    """
    offset = int(np.rint((reference - minimum) / dispersion_first))
    return _Window(
        start=column - offset,
        num=int(np.rint((maximum - minimum) / dispersion_first)),
        wavelength=(reference - offset * dispersion_first) / order,
        dispersion=dispersion_first / order,
    )


def _window(
    header: astropy.io.fits.Header,
    wavelength: u.Quantity,
    order: int,
) -> None | _Window:
    """
    The spectral window of an exposure which holds a line,
    or :obj:`None` if no window holds it.

    An image of SUMER either holds several windows side by side
    (``PIMGTYP = 'MULTIPLE'``),
    each with its own reference wavelength, ``WAVELn``,
    at its own column, ``IREFPIXn``, counted from one,
    and limits ``WAVEMINn`` and ``WAVEMAXn``;
    or one window, the whole image (``PIMGTYP = 'SINGLE'``),
    described by ``CRVAL1``, ``CRPIX1``, ``WAVEMIN``, and ``WAVEMAX``.

    The wavelengths of a window are those of the line it was planned for,
    in the order of that line or in the first order,
    and the files do not say which.
    ``CRVAL1``, at ``CRPIX1``, is in the order of ``CDELT1``,
    which is plain from its size,
    and every column of the image lies on one wavelength scale of the first
    order through it,
    so the place on the detector of a window's reference column,
    divided by its reference wavelength, gives the order of its wavelengths.
    The window holds the line if its limits, in the first order,
    hold the place on the detector of the line.

    Parameters
    ----------
    header
        The primary header of an exposure.
    wavelength
        The wavelength of the line.
    order
        The diffraction order in which the line was observed.
    """
    cdelt = _number(header, "CDELT1")
    order_reference = 1 if cdelt > _dispersion_split else 2
    dispersion_first = cdelt * order_reference
    column_reference = int(_number(header, "CRPIX1")) - 1
    place_reference = _number(header, "CRVAL1") * order_reference
    place = float(typing.cast(float, wavelength.to_value(u.AA))) * order

    if _text(header, "PIMGTYP") == "MULTIPLE":
        for n in range(1, int(_number(header, "ONUMIMG")) + 1):
            column = int(_number(header, f"IREFPIX{n}")) - 1
            label = _number(header, f"WAVEL{n}")
            place_window = (
                place_reference + (column - column_reference) * dispersion_first
            )
            order_label = int(np.rint(place_window / label))
            if order_label not in (1, 2):
                continue
            minimum = _number(header, f"WAVEMIN{n}") * order_label
            maximum = _number(header, f"WAVEMAX{n}") * order_label
            if minimum <= place <= maximum:
                return _window_spanning(
                    column=column,
                    reference=label * order_label,
                    minimum=minimum,
                    maximum=maximum,
                    dispersion_first=dispersion_first,
                    order=order,
                )
        return None

    minimum = _number(header, "WAVEMIN") * order_reference
    maximum = _number(header, "WAVEMAX") * order_reference
    if not minimum <= place <= maximum:
        return None
    return _window_spanning(
        column=column_reference,
        reference=place_reference,
        minimum=minimum,
        maximum=maximum,
        dispersion_first=dispersion_first,
        order=order,
    )


def _extent(filled: np.ndarray, column: int) -> None | tuple[int, int]:
    """
    The first column, and the one after the last, of the run of columns of an
    image which hold data and include a given column,
    or :obj:`None` if no run reaches it.

    Gaps of up to :data:`_gap_max` columns without data are bridged,
    and a run reaches the column if it includes it or ends within that many
    columns of it.

    Parameters
    ----------
    filled
        Whether each column holds data.
    column
        The column the run must reach.
    """
    indices = np.flatnonzero(filled)
    if not indices.size:
        return None
    breaks = np.flatnonzero(np.diff(indices) > _gap_max + 1)
    starts = np.concatenate([indices[:1], indices[breaks + 1]])
    stops = np.concatenate([indices[breaks], indices[~0:]]) + 1
    for first, last in zip(starts, stops):
        if first - _gap_max <= column < last + _gap_max:
            return int(first), int(last)
    return None


def _exposure(
    hdul: astropy.io.fits.HDUList,
    time: astropy.time.Time,
    window: _Window,
    wavelength: u.Quantity,
    order: int,
) -> _Exposure:
    """
    The radiance of the run of read-out columns around a line in one
    exposure, keeping none of the rest of its image.

    Parameters
    ----------
    hdul
        The FITS file of the exposure.
    time
        The start of the exposure.
    window
        The window which holds the line.
    wavelength
        The wavelength of the line.
    order
        The diffraction order of the line.

    Raises
    ------
    ValueError
        If the radiances are not in the unit of the level-1 files.
    """
    hdu = typing.cast(astropy.io.fits.PrimaryHDU, hdul[0])
    header = hdu.header
    if _text(header, "IMGUNITS") != _units_level1:
        raise ValueError(f"Unexpected units {_text(header, 'IMGUNITS')!r}.")

    image = np.asarray(hdu.data, dtype=float)
    filled = np.any(np.isfinite(image) & (image != 0), axis=0)
    column = window.column(float(typing.cast(float, wavelength.to_value(u.AA))))
    extent = _extent(filled, column)
    if extent is None:
        return _Exposure(time, header, window, None, None)

    columns = slice(*extent)
    extension = typing.cast(astropy.io.fits.ImageHDU, hdul["SUMER-RAD-ARRAY"])
    radiometry = np.asarray(extension.data, dtype=float)
    row_order = int(_number(header, "RADORDER", 1)) - 1
    factor = radiometry[order - 1, columns] / radiometry[row_order, columns]
    radiance = image[:, columns] * factor
    radiance[:, ~filled[columns]] = np.nan
    return _Exposure(
        time=time,
        header=header,
        window=window,
        extent=(extent[0] - window.start, extent[1] - window.start),
        radiance=radiance,
    )


def _centroid(
    radiance: na.AbstractScalarArray,
    wavelengths: na.AbstractScalarArray,
    wavelength: u.Quantity,
    axis_wavelength: str,
    velocity_search: u.Quantity = _velocity_search,
) -> u.Quantity:
    """
    The mean position of a line in some exposures:
    the centroid, above its lowest value, of their mean profile near its
    brightest part, which is looked for near the wavelength of the line.

    Parameters
    ----------
    radiance
        The spectra.
    wavelengths
        The edges of the columns.
    wavelength
        The wavelength of the line.
    axis_wavelength
        The logical axis corresponding to changes in wavelength.
    velocity_search
        How far from `wavelength` the brightest part of the profile is
        looked for.

    Raises
    ------
    ValueError
        If the spectra have no data near the wavelength of the line.
    """
    # The mean over every axis but wavelength is a profile along wavelength
    # alone, which is searched as a sequence.
    axes = tuple(a for a in radiance.axes if a != axis_wavelength)
    with warnings.catch_warnings():
        # columns which no exposure read out have no mean
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = _nanmean(radiance, axis=axes)
    along = (axis_wavelength,)
    profile = np.asarray(
        typing.cast(u.Quantity, mean.ndarray_aligned(along)).to_value(_unit_radiance)
    )
    middles = typing.cast(na.ScalarArray, wavelengths.cell_centers(axis_wavelength))
    centers = typing.cast(u.Quantity, middles.ndarray_aligned(along)).to(u.AA)
    velocity = np.asarray(
        centers.to_value(u.km / u.s, equivalencies=u.doppler_optical(wavelength))
    )

    finite = np.isfinite(profile)
    reach = velocity_search.to_value(u.km / u.s)
    candidates = finite & (np.abs(velocity) < reach)
    if not np.any(candidates):
        raise ValueError(
            f"The spectra have no data within {velocity_search} of {wavelength}."
        )
    peak = velocity[candidates][np.argmax(profile[candidates])]

    width = _velocity_centroid.to_value(u.km / u.s)
    near = finite & (np.abs(velocity - peak) < width)
    excess = profile[near] - np.min(profile[near])
    if not np.sum(excess) > 0:
        return u.Quantity(centers[near][np.argmax(profile[near])])
    return u.Quantity(np.sum(excess * centers[near]) / np.sum(excess))


def _vertices(centers: np.ndarray, width: float) -> np.ndarray:
    """
    The edges between consecutive positions along a raster,
    halfway between them, with the outer edges as far beyond the first and
    last positions as the nearest edge is inside them.

    A sequence which holds the slit still has every edge in one place.

    Parameters
    ----------
    centers
        The positions, in order of time.
    width
        The width of a single exposure along the coordinate of `centers`,
        which is negative if the coordinate decreases from one side of the
        slit to the other,
        used for the edges if there is only one position.
    """
    if len(centers) == 1:
        return centers[0] + np.array([-width / 2, width / 2])
    middle = (centers[1:] + centers[:-1]) / 2
    first = centers[0] - (middle[0] - centers[0])
    last = centers[~0] + (centers[~0] - middle[~0])
    return np.concatenate([[first], middle, [last]])


def _shift_pixels(radiance: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """
    The spectra with each pixel shifted by some columns,
    the radiance of each column going into the two columns it overlaps once
    shifted, which keeps the total of each spectrum away from its ends and
    from its columns with no data.

    A column which takes radiance from beyond the ends of the spectrum,
    or from a column with no data, has no data once shifted,
    and a shift of a whole number of columns takes nothing from the next one.

    Parameters
    ----------
    radiance
        The radiances, along the exposures, the slit, and wavelength.
    shift
        For each pixel, along the exposures and the slit or broadcast to them,
        how many columns toward the start of the spectrum it moves.
    """
    num = radiance.shape[~0]
    spectra = radiance.reshape(-1, num)
    shift = np.broadcast_to(shift, radiance.shape[:~0]).ravel()
    whole = np.floor(shift)
    result = np.full(spectra.shape, np.nan)
    # the pixels which move by the same whole number of columns at once
    for number in np.unique(whole):
        index = np.flatnonzero(whole == number)
        selected = spectra[index]
        fraction = (shift[index] - number)[:, np.newaxis]
        low = _columns_after(selected, int(number))
        high = _columns_after(selected, int(number) + 1)
        # a whole number of columns takes nothing from the next column,
        # which may have no data
        shared = (1 - fraction) * low + fraction * high
        result[index] = np.where(fraction > 0, shared, low)
    return result.reshape(radiance.shape)


def _moves(shift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    The moves of the corners of the pixels along one axis,
    from the moves of the pixels interpolated halfway between them and
    extrapolated at the ends, as :func:`_vertices` places the edges of the
    raster steps,
    and the move of each pixel which they give, the mean of the moves of its
    corners,
    which is the move asked for where it changes in proportion to the pixel,
    and a little less than it where it curves.

    Parameters
    ----------
    shift
        The move asked for of each pixel along the axis.
    """
    corners = _vertices(np.asarray(shift, dtype=float), 0)
    return corners, (corners[1:] + corners[:~0]) / 2


def _shift_spectra(radiance: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """
    The spectra with each pixel shifted by some columns, as
    :func:`_shift_pixels` shifts them, with the columns which have no data in
    any pixel, the dead columns of the detector, filled by interpolation
    first, as :func:`_fill_dead_columns` fills them,
    so that the columns beside them keep their data,
    and then left with no data again where they land,
    in the column which takes the larger part of its radiance from them.

    Parameters
    ----------
    radiance
        The radiances, along the exposures, the slit, and wavelength.
    shift
        For each pixel, along the exposures and the slit or broadcast to them,
        how many columns toward the start of the spectrum it moves.
    """
    dead = ~np.any(np.isfinite(radiance), axis=tuple(range(radiance.ndim - 1)))
    result = _shift_pixels(_fill_dead_columns(radiance), shift)
    if not np.any(dead):
        return result
    dead = np.broadcast_to(dead.astype(float), radiance.shape)
    landed = _shift_pixels(dead, np.round(shift))
    return np.where(landed == 1, np.nan, result)


def _columns_after(radiance: np.ndarray, number: int) -> np.ndarray:
    """
    The spectra with each column taking the radiance of the column a number
    of columns after it, or no data where that lies beyond the ends of the
    spectrum.

    Parameters
    ----------
    radiance
        The radiances, along wavelength last.
    number
        How many columns after each column the one it takes lies,
        which is negative for a column before it.
    """
    num = radiance.shape[~0]
    result = np.full(radiance.shape, np.nan)
    if abs(number) >= num:
        return result
    if number >= 0:
        result[..., : num - number] = radiance[..., number:]
    else:
        result[..., -number:] = radiance[..., : num + number]
    return result


def _fill_dead_columns(radiance: np.ndarray) -> np.ndarray:
    """
    The spectra with each column which has no data in any pixel,
    a dead column of the detector,
    filled by linear interpolation between the nearest columns with data on
    either side, where there are such columns on both sides.

    Parameters
    ----------
    radiance
        The radiances, along the exposures, the slit, and wavelength.
    """
    alive = np.flatnonzero(np.any(np.isfinite(radiance), axis=(0, 1)))
    result = radiance.copy()
    if not alive.size:
        return result
    dead = np.setdiff1d(np.arange(alive[0], alive[~0] + 1), alive)
    for column in dead:
        left = alive[alive < column][~0]
        right = alive[alive > column][0]
        weight = (column - left) / (right - left)
        result[..., column] = (1 - weight) * radiance[..., left]
        result[..., column] += weight * radiance[..., right]
    return result


def _centroids_pixels(
    radiance: np.ndarray,
    velocity: np.ndarray,
    velocity_band: float,
    fraction_bright: float,
) -> np.ndarray:
    """
    The centroid of the line within `velocity_band` of zero velocity in each
    bright pixel, or not a number (NaN) in the other pixels.

    A pixel is used only if every column of the band has data,
    and it is bright if its radiance over the band is more than
    `fraction_bright` of the 95th percentile of those radiances.

    Parameters
    ----------
    radiance
        The radiances, along the exposures, the slit, and wavelength.
    velocity
        The Doppler velocity of the middle of each column.
    velocity_band
        The half width of the band, in the unit of `velocity`.
    fraction_bright
        The least radiance of a bright pixel over the band,
        relative to the 95th percentile of those radiances.
    """
    band = np.abs(velocity) <= velocity_band
    inside = radiance[..., band]
    observed = np.all(np.isfinite(inside), axis=~0)
    result = np.full(radiance.shape[:~0], np.nan)
    if not np.any(observed):
        return result
    filled = np.where(observed[..., np.newaxis], inside, 0)
    total = filled.sum(axis=~0)
    threshold = fraction_bright * np.percentile(total[observed], 95)
    bright = observed & (total > threshold) & (total > 0)
    np.divide((filled * velocity[band]).sum(axis=~0), total, out=result, where=bright)
    return result


def _centroids_rows(
    radiance: np.ndarray,
    velocity: np.ndarray,
    velocity_band: float,
    fraction_bright: float,
    num_min: int,
) -> np.ndarray:
    """
    For each row of the slit, the median over its bright pixels of the
    centroid of the line within `velocity_band` of zero velocity,
    as :func:`_centroids_pixels` finds it in each,
    or not a number (NaN) for a row with fewer than `num_min` bright pixels.

    Parameters
    ----------
    radiance
        The radiances, along the exposures, the slit, and wavelength.
    velocity
        The Doppler velocity of the middle of each column.
    velocity_band
        The half width of the band, in the unit of `velocity`.
    fraction_bright
        The least radiance of a bright pixel over the band,
        relative to the 95th percentile of those radiances.
    num_min
        The least number of bright pixels in a row for its median.
    """
    centroid = _centroids_pixels(radiance, velocity, velocity_band, fraction_bright)
    bright = np.isfinite(centroid)
    result = np.full(radiance.shape[1], np.nan)
    for j in np.flatnonzero(bright.sum(axis=0) >= num_min):
        result[j] = np.median(centroid[bright[:, j], j])
    return result


def _runs(num: int, num_run: int) -> list[np.ndarray]:
    """
    The indices of some elements, divided into runs of nearly equal length,
    some of which are empty if there are fewer elements than runs.

    Parameters
    ----------
    num
        The number of elements.
    num_run
        The number of runs.
    """
    return np.array_split(np.arange(num), num_run)


def _middles(coordinate: np.ndarray, num_run: int) -> np.ndarray:
    """
    The mean coordinate of each run of elements, as :func:`_runs` divides
    them, or not a number (NaN) for an empty run.

    Parameters
    ----------
    coordinate
        The coordinate of each element.
    num_run
        The number of runs.
    """
    result = np.full(num_run, np.nan)
    for i, run in enumerate(_runs(coordinate.size, num_run)):
        if run.size:
            result[i] = np.mean(coordinate[run])
    return result


def _centroids_blocks(
    radiance: np.ndarray,
    velocity: np.ndarray,
    velocity_band: float,
    fraction_bright: float,
    num_min: int,
    num_block: int,
) -> np.ndarray:
    """
    For each block of the spectra, the median over its bright pixels of the
    centroid of the line within `velocity_band` of zero velocity,
    as :func:`_centroids_pixels` finds it in each,
    or not a number (NaN) for a block with fewer than `num_min` bright pixels.

    The spectra are divided into `num_block` runs along each of their first
    two axes, as :func:`_runs` divides them,
    and the result is along the runs of each.

    Parameters
    ----------
    radiance
        The radiances, along two axes, such as the exposures and the slit,
        and wavelength.
    velocity
        The Doppler velocity of the middle of each column.
    velocity_band
        The half width of the band, in the unit of `velocity`.
    fraction_bright
        The least radiance of a bright pixel over the band,
        relative to the 95th percentile of those radiances.
    num_min
        The least number of bright pixels in a block for its median.
    num_block
        The number of runs along each axis.
    """
    centroid = _centroids_pixels(radiance, velocity, velocity_band, fraction_bright)
    result = np.full((num_block, num_block), np.nan)
    for i, run_i in enumerate(_runs(centroid.shape[0], num_block)):
        for j, run_j in enumerate(_runs(centroid.shape[1], num_block)):
            block = centroid[run_i][:, run_j]
            block = block[np.isfinite(block)]
            if block.size >= num_min:
                result[i, j] = np.median(block)
    return result


def _fit_robust(
    design: np.ndarray,
    values: np.ndarray,
    enough: Callable[[np.ndarray], bool],
) -> tuple[np.ndarray, np.ndarray]:
    """
    The coefficients of a linear model fitted to some points by least squares,
    and fitted again without the points more than four robust standard
    deviations from it, if the points kept are enough,
    and which points were kept, all of them if it was not fitted again.

    Parameters
    ----------
    design
        The design matrix, along the points and the coefficients.
    values
        The value of each point.
    enough
        Whether the points kept, given as a mask, are enough to fit again.
    """
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    residual = values - design @ coefficients
    scatter = 1.4826 * np.median(np.abs(residual))
    kept = np.abs(residual) <= 4 * scatter
    if scatter > 0 and enough(kept):
        coefficients, *_ = np.linalg.lstsq(design[kept], values[kept], rcond=None)
        return coefficients, kept
    return coefficients, np.ones_like(kept)


def _design_plane(coordinate: np.ndarray, other: np.ndarray) -> None | np.ndarray:
    """
    The design matrix of a plane in a coordinate and another, along the points
    and the constant, the slope along the coordinate, and the slope along the
    other,
    or of a straight line in the coordinate alone, without the last,
    if the points all lie at one value of the other coordinate,
    or :obj:`None` if the points do not tell the slope along the coordinate,
    since they lie at one value of it,
    or on one straight line which crosses both coordinates.

    Parameters
    ----------
    coordinate
        The coordinate of each point.
    other
        The other coordinate of each point.
    """
    plane = np.stack([np.ones_like(coordinate), coordinate, other], axis=~0)
    if coordinate.size >= 3 and np.linalg.matrix_rank(plane) == 3:
        return plane
    line = plane[:, :2]
    if np.ptp(other) == 0 and np.linalg.matrix_rank(line) == 2:
        return line
    return None


def _slope_plane(
    coordinate: np.ndarray,
    other: np.ndarray,
    value: np.ndarray,
) -> float:
    """
    The slope along a coordinate of a plane in it and another coordinate,
    fitted to some points by least squares,
    and fitted again without the points more than four robust standard
    deviations from it,
    or of a straight line where the points lie at one value of the other
    coordinate,
    or not a number (NaN) where the points with values do not tell the slope,
    as :func:`_design_plane` decides.

    Parameters
    ----------
    coordinate
        The coordinate of each point.
    other
        The other coordinate of each point.
    value
        The value of each point, or NaN for a point with none.
    """
    finite = np.isfinite(value)
    if not np.any(finite):
        return np.nan
    design = _design_plane(coordinate[finite], other[finite])
    if design is None:
        return np.nan
    num_coefficient = design.shape[~0]

    def enough(kept: np.ndarray) -> bool:
        """Whether the points kept still tell every coefficient."""
        return bool(np.linalg.matrix_rank(design[kept]) == num_coefficient)

    coefficients, _ = _fit_robust(design, value[finite], enough)
    return float(coefficients[1])


def _slope_blocks(
    centroid: np.ndarray,
    coordinate: np.ndarray,
    other: np.ndarray,
) -> float:
    """
    The slope along a coordinate of the plane through the median centroids of
    the blocks of the spectra, as :func:`_slope_plane` fits it, with each
    block at the mean of the coordinates of its elements.

    Parameters
    ----------
    centroid
        The median centroid of each block, along the runs of the other
        coordinate and the runs of the coordinate,
        as :func:`_centroids_blocks` finds them.
    coordinate
        The coordinate of each element along the second axis of the spectra.
    other
        The coordinate of each element along the first axis of the spectra.
    """
    middles_other, middles = np.meshgrid(
        _middles(other, centroid.shape[0]),
        _middles(coordinate, centroid.shape[1]),
        indexing="ij",
    )
    return _slope_plane(middles.ravel(), middles_other.ravel(), centroid.ravel())


def _secant(
    measure: Callable[[float], float],
    measured_first: float,
    limit: float,
    tolerance: float,
    num_iteration: int,
) -> float:
    """
    The size of a shift which leaves least of itself in the measurements once
    it is removed, found by the secant method from removing none,
    or zero if none of those tried measured less than removing none.

    The measurements of a line within a band take in a fraction of a shift,
    so each step divides what is still measured by the fraction the last step
    took in.
    The search stops once a shift measures less than `tolerance`,
    or can no longer be measured,
    or the measurements respond to a step by less than :data:`_response_min`
    or more than :data:`_response_max` of it, as no line's would,
    or it cannot step any further within `limit`,
    or after `num_iteration` steps.

    Parameters
    ----------
    measure
        What is measured once a shift of a size is removed,
        or not a number (NaN) if it cannot be measured.
    measured_first
        What is measured with no shift removed.
    limit
        The largest size of a shift, either way.
    tolerance
        How small a measurement has to be to stop the search.
    num_iteration
        The most times the shift is measured again.
    """
    size_old, measured_old = 0.0, measured_first
    tried = {size_old: measured_old}
    size = float(np.clip(measured_old, -limit, limit))
    for _ in range(num_iteration):
        if size == size_old:
            break
        measured_new = measure(size)
        if not np.isfinite(measured_new):
            break
        tried[size] = measured_new
        if abs(measured_new) < tolerance:
            break
        # the measurements of a line take in a fraction of the shift removed
        response = -(measured_new - measured_old) / (size - size_old)
        if not _response_min <= response <= _response_max:
            break
        size_next = float(np.clip(size + measured_new / response, -limit, limit))
        size_old, measured_old = size, measured_new
        size = size_next
    return min(tried, key=lambda s: abs(tried[s]))


@dataclasses.dataclass(frozen=True)
class _Band:
    """
    The spectra over which a line is measured, within a band around zero
    velocity, as :meth:`SpectrographObservation._band` cuts them.

    The wavelengths of the pixels can differ by a shift from one pixel to the
    next, once :meth:`SpectrographObservation.remove_drift`,
    :meth:`SpectrographObservation.remove_trend`, or
    :meth:`SpectrographObservation.remove_tilt` have moved them,
    so the spectra are measured on one set of columns, :attr:`velocity`,
    onto which :meth:`aligned` resamples them.
    """

    cube: np.ndarray
    """
    The radiances of the band and the columns around it, as the files place
    them, along the exposures, the slit, and wavelength,
    with the columns which have no data in any pixel filled by interpolation.
    """

    offset: np.ndarray
    """
    How far the Doppler velocities of the columns of each pixel lie below
    those of :attr:`velocity`, in kilometers per second,
    along the exposures and the slit, or broadcast to them.
    """

    velocity: np.ndarray
    """
    The Doppler velocity of the middle of each column on which the spectra are
    measured, in kilometers per second.
    """

    in_band: np.ndarray
    """Whether each column is within the band."""

    step: float
    """The Doppler velocity from one column to the next, in kilometers per second."""

    def aligned(self, shift: float | np.ndarray = 0) -> np.ndarray:
        """
        The radiances resampled onto the columns of :attr:`velocity`,
        with the line of each pixel moved toward the blue by a shift,
        as :func:`_shift_pixels` moves them.

        Parameters
        ----------
        shift
            For each pixel, along the exposures and the slit or broadcast to
            them, the Doppler velocity in kilometers per second by which its
            line is moved toward the blue,
            as if its wavelengths were moved toward the red by as much.
        """
        return _shift_pixels(self.cube, (self.offset + shift) / self.step)


def _remove_line(
    band: _Band,
    along_exposures: bool,
    coordinate: np.ndarray,
    other: np.ndarray,
    span_min: float,
    velocity_band: float,
    fraction_bright: float,
    num_min: int,
    tolerance: float,
    num_iteration: int,
) -> None | np.ndarray:
    """
    The Doppler velocity, in kilometers per second, by which to move the line
    of each row of the slit, or of each exposure, toward the blue to remove a
    shift of the line which changes in proportion to a coordinate of them,
    as :meth:`SpectrographObservation.remove_tilt` and
    :meth:`SpectrographObservation.remove_trend` describe,
    or :obj:`None` if nothing is to be removed.

    Parameters
    ----------
    band
        The spectra over which the line is measured.
    along_exposures
        Whether the line changes along the exposures,
        rather than along the rows of the slit.
    coordinate
        The coordinate of each row, or of each exposure.
    other
        The coordinate of each exposure, or of each row,
        in which the plane is also fitted.
    span_min
        The least span of the coordinates of the rows, or exposures, whose
        centroids are measured, in the unit of `coordinate`.
    velocity_band
        The half width of the band, in kilometers per second.
    fraction_bright
        The least radiance of a bright pixel over the band,
        relative to the 95th percentile of those radiances.
    num_min
        The least number of bright pixels in a block for its median.
    tolerance
        How small the change of the centroids across the rows, or exposures,
        measured has to be once the line is removed, in kilometers per second.
    num_iteration
        The most times the line is measured again, after it is first
        measured as the spectra are.
    """

    def cube(shift: np.ndarray) -> np.ndarray:
        """
        The radiances measured, with the line of each element of `coordinate`
        moved toward the blue by a shift, in km/s, as
        :meth:`SpectrographObservation._with_shift` would move it,
        along `other`, `coordinate`, and wavelength.
        """
        _, moved = _moves(shift)
        if along_exposures:
            return np.swapaxes(band.aligned(moved[:, np.newaxis]), 0, 1)
        return band.aligned(moved[np.newaxis, :])

    def centroids(shift: np.ndarray) -> np.ndarray:
        """The centroid of each block, with the line moved by a shift, in km/s."""
        return _centroids_blocks(
            radiance=cube(shift),
            velocity=band.velocity,
            velocity_band=velocity_band,
            fraction_bright=fraction_bright,
            num_min=num_min,
            num_block=_num_block,
        )

    aligned = cube(np.zeros_like(coordinate))
    centroid = _centroids_blocks(
        radiance=aligned,
        velocity=band.velocity,
        velocity_band=velocity_band,
        fraction_bright=fraction_bright,
        num_min=num_min,
        num_block=_num_block,
    )
    runs = _runs(coordinate.size, _num_block)
    measured_runs = [
        run for j, run in enumerate(runs) if np.any(np.isfinite(centroid[:, j]))
    ]
    if len(measured_runs) < 2:
        return None
    span = float(np.ptp(coordinate[np.concatenate(measured_runs)]))
    if span <= 0 or span < span_min:
        return None

    # the shift is zero at the middle of the rows weighted by their
    # radiance in the band, which keeps the mean profile where it is
    weight = np.nansum(aligned[..., band.in_band], axis=(0, 2))
    middle = float(np.sum(weight * coordinate) / np.sum(weight))

    def measured(slope: float) -> float:
        """The slope of the centroids, with the line moved by a slope."""
        return _slope_blocks(
            centroids(slope * (coordinate - middle)), coordinate, other
        )

    measured_first = _slope_blocks(centroid, coordinate, other)
    slope_min = tolerance / span
    if not np.isfinite(measured_first) or abs(measured_first) < slope_min:
        return None
    best = _secant(
        measure=measured,
        measured_first=measured_first,
        limit=2 * velocity_band / span,
        tolerance=slope_min,
        num_iteration=num_iteration,
    )
    if best == 0:
        return None
    return best * (coordinate - middle)


def _centroids_exposures(
    radiance: np.ndarray,
    velocity: np.ndarray,
    velocity_band: float,
    fraction_bright: float,
    num_min: int,
) -> np.ndarray:
    """
    For each exposure, the median over its bright pixels of the centroid of
    the line within `velocity_band` of zero velocity,
    as :func:`_centroids_rows` finds it for each row of the slit.

    Parameters
    ----------
    radiance
        The radiances, along the exposures, the slit, and wavelength.
    velocity
        The Doppler velocity of the middle of each column.
    velocity_band
        The half width of the band, in the unit of `velocity`.
    fraction_bright
        The least radiance of a bright pixel over the band,
        relative to the 95th percentile of those radiances.
    num_min
        The least number of bright pixels in an exposure for its median.
    """
    return _centroids_rows(
        radiance=np.swapaxes(radiance, 0, 1),
        velocity=velocity,
        velocity_band=velocity_band,
        fraction_bright=fraction_bright,
        num_min=num_min,
    )


def _design_sinusoid(time: np.ndarray, period: float) -> np.ndarray:
    """
    The design matrix of a straight line plus a sinusoid of a period:
    a column of ones, the times, and the cosine and sine of the period.

    Parameters
    ----------
    time
        The times.
    period
        The period, in the unit of `time`.
    """
    phase = 2 * np.pi * time / period
    return np.stack([np.ones_like(time), time, np.cos(phase), np.sin(phase)], axis=~0)


def _sinusoid_coefficients(
    time: np.ndarray,
    values: np.ndarray,
    period: float,
) -> np.ndarray:
    """
    The coefficients of the cosine and sine of a sinusoid of a period
    which, with a straight line, is fitted to some points,
    fitted again without the points more than four robust standard deviations
    from it.

    Parameters
    ----------
    time
        The times of the points.
    values
        The values of the points.
    period
        The period, in the unit of `time`.
    """
    design = _design_sinusoid(time, period)
    coefficients, _ = _fit_robust(design, values, _enough_sinusoid)
    return coefficients[2:]


def _enough_sinusoid(kept: np.ndarray) -> bool:
    """
    Whether the points kept, given as a mask, are enough to fit a straight
    line plus a sinusoid again.

    Parameters
    ----------
    kept
        Whether each point is kept.
    """
    return bool(np.count_nonzero(kept) >= _num_sinusoid)


def _sinusoid(
    time: np.ndarray,
    values: np.ndarray,
    periods: np.ndarray,
) -> tuple[float, np.ndarray]:
    """
    The period, of several, of the sinusoid which, with a straight line,
    fits some points best by least squares,
    chosen again without the points more than four robust standard
    deviations from the first fit,
    and the coefficients of its cosine and sine,
    as :func:`_sinusoid_coefficients` fits them.

    Parameters
    ----------
    time
        The times of the points.
    values
        The values of the points.
    periods
        The periods tried, in the unit of `time`.
    """

    def best(time: np.ndarray, values: np.ndarray) -> float:
        """The period which fits some points best by least squares."""
        costs = []
        for period in periods:
            design = _design_sinusoid(time, float(period))
            coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
            costs.append(float(np.sum(np.square(values - design @ coefficients))))
        return float(periods[int(np.argmin(costs))])

    period = best(time, values)
    _, kept = _fit_robust(_design_sinusoid(time, period), values, _enough_sinusoid)
    if not np.all(kept):
        period = best(time[kept], values[kept])
    return period, _sinusoid_coefficients(time, values, period)


@dataclasses.dataclass(eq=False, repr=False)
class SpectrographObservation(
    na.FunctionArray[
        na.TemporalDopplerPositionalVectorArray,
        na.ScalarArray,
    ],
):
    """
    A sequence of exposures of one spectral window of the
    Solar Ultraviolet Measurements of Emitted Radiation (SUMER) spectrograph,
    in the radiances of its level-1 files.

    Each exposure is the spectrum along the slit at one place on the Sun.
    A raster steps the slit across the Sun from one exposure to the next,
    so the exposures are arranged along :attr:`axis_detector_x`
    in order of time,
    with the slit along :attr:`axis_detector_y`
    and the spectrum along :attr:`axis_wavelength`.
    A sequence which sweeps the same field more than once
    goes back and forth along :attr:`axis_detector_x`,
    so select one sweep by its times to get a map of the field.
    A sequence which holds the slit still (``RASTYPE = 'TEMPORAL'``)
    has every edge along :attr:`axis_detector_x` in one place,
    so it is a series in time rather than a map.
    The detector has more rows than a slit of 120 or 300 arcseconds lights,
    and the rows beyond the ends of the slit hold no signal.

    The spectrum is that of the columns around the line which hold data in
    any exposure, and each exposure is not a number (NaN) in the columns
    outside its own data, and in its dead columns,
    so integrate over wavelength with :func:`numpy.nansum`.
    The windows of an image are the parts of the detector which were read out,
    and those around one line can lie side by side,
    so the spectrum can reach past the limits of the window the line was
    planned for, into its neighbours,
    and it can also start or end a few columns from those limits,
    where the files place the read-out data a few columns from the window.

    The coordinates are at the edges of each pixel, as in the other sun-data
    packages:
    the time of each edge along :attr:`axis_detector_x` is the start of an
    exposure, ``DATE_OBS``, and the last is the end of the last exposure;
    the positions are those of the coordinate system of each file,
    with each edge of a raster step halfway between the two exposures beside
    it, and with the slit turned from solar north by the roll of the
    instrument, which the files give as ``ANGLE``,
    and which is two degrees or less in most files but 119 degrees in some
    of 1999;
    and the wavelengths are those of the line which was observed,
    in :attr:`order`.

    SUMER has no absolute wavelength scale:
    the files place the wavelength a window was planned for at a reference
    column, and the line usually lies within a few columns of it,
    tens of kilometers per second in Doppler velocity,
    but in some files as much as 17 columns from it.
    So by default the wavelengths are shifted to put the mean position of the
    line in the loaded exposures at its rest wavelength,
    which removes any real net shift of the region too,
    and :attr:`shift_wavelength` records the shift.
    :meth:`remove_drift`, :meth:`remove_trend`, and :meth:`remove_tilt`
    move the wavelengths of each exposure, or of each row of the slit,
    further, to remove the shifts of the spectrum which SUMER makes during an
    observation, without resampling the radiances,
    so the wavelengths can then differ by a shift from one pixel to the next.
    They then vary along :attr:`axis_detector_x` and :attr:`axis_detector_y`
    too, at the edges of the pixels as the other coordinates are,
    so the wavelengths of a pixel are the mean of those of its corners,
    as ``cell_centers`` along all three axes gives them,
    and :meth:`regrid_wavelength` resamples the spectra once onto one set of
    wavelengths for what needs it.

    The radiances are those of the level-1 files, which are calibrated for the
    first order of the grating (``RADORDER = 1``) per angstrom.
    For a line in the second order they are multiplied by the ratio of the
    second-order to the first-order radiometry of each column of the detector,
    which each file holds in its ``SUMER-RAD-ARRAY`` extension,
    and are then per angstrom of the second order,
    which gives quiet-Sun radiances of O V 629.7 angstroms
    that agree with those of :cite:t:`Vernazza1978`.
    """

    timedelta: u.Quantity | na.AbstractScalar = dataclasses.field(
        default_factory=lambda: 0 * u.s,
    )
    """The exposure time of each exposure."""

    order: int = 1
    """The diffraction order of the wavelengths and the radiances."""

    detector: str = "A"
    """The detector which recorded the exposures, ``A`` or ``B``."""

    slit: str = ""
    """The slit, as the files name it, such as ``<2> 1.0" * 300" centered``."""

    shift_wavelength: u.Quantity | na.AbstractScalar = dataclasses.field(
        default_factory=lambda: 0 * u.AA,
    )
    """
    How far the wavelengths of each pixel were moved from those the files give,
    by :meth:`from_level1` to zero the line as it was asked to,
    and by :meth:`remove_drift`, :meth:`remove_trend`, and
    :meth:`remove_tilt`, along the exposures and the slit once they have
    moved them.
    Add it to the wavelengths to get those of the files,
    which holds after :meth:`regrid_wavelength` too.
    """

    axis_wavelength: str = "wavelength"
    """The logical axis corresponding to changes in wavelength."""

    axis_detector_x: str = "detector_x"
    """
    The logical axis corresponding to changes in detector :math:`x`-coordinate,
    which is the exposures, in order of time.
    """

    axis_detector_y: str = "detector_y"
    """
    The logical axis corresponding to changes in detector :math:`y`-coordinate,
    which is the position along the slit.
    """

    @classmethod
    def from_level1(
        cls,
        path: str | os.PathLike | Sequence[str | os.PathLike] | na.AbstractScalarArray,
        wavelength: u.Quantity,
        order: int,
        time_start: None | str | astropy.time.Time = None,
        time_stop: None | str | astropy.time.Time = None,
        timedelta: None | u.Quantity = None,
        slit: None | str = None,
        velocity_zero: None | Literal["mean"] | u.Quantity = "mean",
        velocity_search: u.Quantity = _velocity_search,
        axis_wavelength: str = "wavelength",
        axis_detector_x: str = "detector_x",
        axis_detector_y: str = "detector_y",
    ) -> "SpectrographObservation":
        """
        Load the exposures of one spectral window from level-1 files of SUMER.

        An exposure is kept if it began in the time range,
        has a window which holds `wavelength`,
        and has the exposure time and slit asked for, if they are given.
        Interleaved sequences of one study can share a time range and a
        window, so give `timedelta` and `slit` to keep only one of them.

        Parameters
        ----------
        path
            One level-1 file, or several, such as those downloaded by
            :func:`soho.sumer.download`.
        wavelength
            A wavelength in the window to load,
            usually that of the line it was planned for,
            in the order given by `order`.
            It is also the rest wavelength of the result.
        order
            The diffraction order in which the window observed `wavelength`,
            1 or 2,
            which the files do not record for a window of its own.
            For example, O V 629.7 angstroms is observed in the second order.
        time_start
            The earliest start of the exposures.
            If :obj:`None`, there is no earliest start.
        time_stop
            The time before which the exposures must start.
            If :obj:`None`, there is no latest start.
        timedelta
            The exposure time of the exposures to keep,
            within a thousandth of it.
            If :obj:`None`, exposures of any length are kept.
        slit
            The slit of the exposures to keep, as the files name it.
            If :obj:`None`, exposures through any slit are kept.
        velocity_zero
            Where to put the zero of the Doppler velocity,
            since SUMER has no absolute wavelength scale.
            If ``"mean"`` (the default), the wavelengths are shifted to put the
            mean position of the line in the kept exposures at `wavelength`,
            the line being the brightest part of their mean profile within
            `velocity_search` of where the files put it.
            If a velocity, they are shifted to put that velocity,
            on the scale the files give, at `wavelength`.
            If :obj:`None`, the wavelengths are those the files give.
        velocity_search
            How far from where the files put `wavelength` the line is looked
            for, if `velocity_zero` is ``"mean"``.
            The default, 100 kilometers per second, is enough for most files,
            but some are off by as much as 17 columns,
            such as some of the rasters of O V 629.7 angstroms of 1996, 2005,
            and 2007, which need about 200 kilometers per second.
            A wider search reaches more of the other lines in the window,
            and takes one which is brighter for the line,
            as it would take N V 1242.8 angstroms, 18 columns away,
            for Fe XII 1242.0 angstroms.
        axis_wavelength
            The logical axis corresponding to changes in wavelength.
        axis_detector_x
            The logical axis of the exposures.
        axis_detector_y
            The logical axis corresponding to the position along the slit.

        Raises
        ------
        ValueError
            If no exposure is kept,
            or if the kept exposures do not share one window, one detector,
            one slit, and one roll of the instrument, to within a degree.
        NotImplementedError
            If the kept exposures are binned.
        """
        if isinstance(path, na.AbstractScalarArray):
            paths = [str(p) for p in np.asarray(path.ndarray).flat]
        elif isinstance(path, (str, os.PathLike)):
            paths = [path]
        else:
            paths = list(path)

        start = None if time_start is None else astropy.time.Time(time_start)
        stop = None if time_stop is None else astropy.time.Time(time_stop)

        exposures: list[_Exposure] = []
        for p in paths:
            for content in _members(p):
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=_message_ascii)
                    hdul = astropy.io.fits.open(io.BytesIO(content))
                    hdu = typing.cast(astropy.io.fits.PrimaryHDU, hdul[0])
                    header = hdu.header
                # Some exposures have a header but no image.
                if header.get("NAXIS", 0) != 2:
                    continue
                time = astropy.time.Time(_text(header, "DATE_OBS"))
                if start is not None and time < start:
                    continue
                if stop is not None and not time < stop:
                    continue
                if timedelta is not None:
                    exposure = _number(header, "EXPTIME") * u.s
                    if abs(exposure - timedelta) > _tolerance_timedelta * timedelta:
                        continue
                if slit is not None and _text(header, "SLIT") != slit.strip():
                    continue
                window = _window(header, wavelength, order)
                if window is None:
                    continue
                if (_number(header, "BINX", 1), _number(header, "BINY", 1)) != (1, 1):
                    raise NotImplementedError("Binned exposures are not supported yet.")
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=_message_ascii)
                    exposures.append(_exposure(hdul, time, window, wavelength, order))

        if not exposures:
            raise ValueError(
                f"No exposure in {paths} has a window holding {wavelength}"
                " which matches the selection."
            )

        exposures.sort(key=lambda e: float(typing.cast(float, e.time.jd)))
        headers = [e.header for e in exposures]
        windows = [e.window for e in exposures]

        window = windows[0]
        for w in windows:
            num = abs(w.num - window.num) > 1
            shift = abs(w.middle - window.middle) / window.dispersion
            stretch = abs(w.dispersion / window.dispersion - 1)
            if num or shift > _tolerance_window or stretch > _tolerance_dispersion:
                raise ValueError(
                    f"The exposures differ in their window, {window} and {w}; "
                    "select one sequence with the time range, `timedelta`, or `slit`."
                )

        for key, values in (
            ("detector", [_text(h, "DETECTOR") for h in headers]),
            ("slit", [_text(h, "SLIT") for h in headers]),
            ("number of rows", [_number(h, "NAXIS2") for h in headers]),
            ("pixel size along the slit", [_number(h, "CDELT2") for h in headers]),
        ):
            if len(set(values)) > 1:
                raise ValueError(
                    f"The exposures differ in their {key}, {sorted(set(map(str, values)))}; "
                    "select one sequence with the time range, `timedelta`, or `slit`."
                )

        # The exposures are turned by their mean roll,
        # taken around the circle so that rolls on either side of 180 degrees
        # are near each other.
        rolls = np.deg2rad([_number(h, "ANGLE") for h in headers])
        angle = np.arctan2(np.mean(np.sin(rolls)), np.mean(np.cos(rolls)))
        spread = np.rad2deg(np.abs((rolls - angle + np.pi) % (2 * np.pi) - np.pi).max())
        if spread > _tolerance_roll:
            raise ValueError(
                f"The exposures differ in their roll, ANGLE, by up to {spread:.2f} "
                "degrees from their mean; "
                "select one sequence with the time range, `timedelta`, or `slit`."
            )

        header = headers[0]

        # The columns around the line which hold data in any exposure,
        # counted from the start of the window.
        # A sequence can mix images of one window with images of several,
        # which hold the same window in other columns.
        extents = [e.extent for e in exposures if e.extent is not None]
        lower = min(e[0] for e in extents) if extents else 0
        upper = max(e[1] for e in extents) if extents else window.num
        num_row = int(_number(header, "NAXIS2"))
        radiance = np.full((len(exposures), num_row, upper - lower), np.nan)
        for i, e in enumerate(exposures):
            if e.extent is not None and e.radiance is not None:
                index = slice(e.extent[0] - lower, e.extent[1] - lower)
                radiance[i, :, index] = e.radiance

        outputs = na.ScalarArray(
            ndarray=radiance << _unit_radiance,
            axes=(axis_detector_x, axis_detector_y, axis_wavelength),
        )

        # The wavelengths are the median of those of the exposures,
        # which differ by much less than a column.
        wavelength_first = np.median([w.wavelength for w in windows])
        dispersion = np.median([w.dispersion for w in windows])
        index_column = lower + np.arange(upper - lower + 1) - 0.5
        wavelengths = na.ScalarArray(
            ndarray=(wavelength_first + index_column * dispersion) << u.AA,
            axes=axis_wavelength,
        )

        rest = wavelength.to(u.AA)
        if velocity_zero is None:
            shift = u.Quantity(0, u.AA)
        elif isinstance(velocity_zero, str):
            if velocity_zero != "mean":
                raise ValueError(f"{velocity_zero=} not recognized.")
            centroid = _centroid(
                radiance=outputs,
                wavelengths=wavelengths,
                wavelength=rest,
                axis_wavelength=axis_wavelength,
                velocity_search=velocity_search,
            )
            shift = u.Quantity(centroid - rest)
        else:
            zero = velocity_zero.to(u.AA, equivalencies=u.doppler_optical(rest))
            shift = u.Quantity(zero - rest)
        wavelengths = wavelengths - shift

        index_row = np.arange(num_row + 1) + 0.5
        offset_y = (index_row - _number(header, "CRPIX2")) * _number(header, "CDELT2")

        # The slit lies along the y axis of the instrument,
        # and the width of the slit along its x axis,
        # which are turned from those of the files by the roll of the
        # instrument.
        cos = np.cos(angle)
        sin = np.sin(angle)

        width = _number(header, "IXWIDTH")
        x = _vertices(np.array([_number(h, "CRVAL3") for h in headers]), width * cos)
        y = _vertices(np.array([_number(h, "CRVAL2") for h in headers]), width * sin)

        time_vertices = astropy.time.Time(
            [e.time.isot for e in exposures] + [_text(headers[~0], "DATE_END")],
        )

        inputs = na.TemporalDopplerPositionalVectorArray(
            time=na.ScalarArray(
                typing.cast(np.ndarray, time_vertices),
                axes=axis_detector_x,
            ),
            wavelength=wavelengths,
            wavelength_rest=wavelength,
            position=na.Cartesian2dVectorArray(
                x=na.ScalarArray(x << u.arcsec, axes=axis_detector_x)
                - na.ScalarArray(offset_y * sin << u.arcsec, axes=axis_detector_y),
                y=na.ScalarArray(y << u.arcsec, axes=axis_detector_x)
                + na.ScalarArray(offset_y * cos << u.arcsec, axes=axis_detector_y),
            ),
        )

        return cls(
            inputs=inputs,
            outputs=outputs,
            timedelta=na.ScalarArray(
                np.array([_number(h, "EXPTIME") for h in headers]) << u.s,
                axes=axis_detector_x,
            ),
            order=order,
            detector=_text(header, "DETECTOR"),
            slit=_text(header, "SLIT"),
            shift_wavelength=shift,
            axis_wavelength=axis_wavelength,
            axis_detector_x=axis_detector_x,
            axis_detector_y=axis_detector_y,
        )

    @classmethod
    def from_time_range(
        cls,
        time_start: str | astropy.time.Time,
        time_stop: str | astropy.time.Time,
        wavelength: u.Quantity,
        order: int,
        timedelta: None | u.Quantity = None,
        slit: None | str = None,
        velocity_zero: None | Literal["mean"] | u.Quantity = "mean",
        velocity_search: u.Quantity = _velocity_search,
        axis_wavelength: str = "wavelength",
        axis_detector_x: str = "detector_x",
        axis_detector_y: str = "detector_y",
        directory: None | pathlib.Path = None,
        overwrite: bool = False,
        num_retry: int = 5,
    ) -> "SpectrographObservation":
        """
        Find the level-1 files of SUMER which observed a time range in ESA's
        catalogue of SOHO, download them from the SOHO archive,
        and load the exposures of one spectral window which began in it.

        Parameters
        ----------
        time_start
            The earliest start of the exposures.
        time_stop
            The time before which the exposures must start.
        wavelength
            A wavelength in the window to load, in the order given by `order`.
        order
            The diffraction order in which the window observed `wavelength`.
        timedelta
            The exposure time of the exposures to keep,
            within a thousandth of it.
            If :obj:`None`, exposures of any length are kept.
        slit
            The slit of the exposures to keep, as the files name it.
            If :obj:`None`, exposures through any slit are kept.
        velocity_zero
            Where to put the zero of the Doppler velocity,
            since SUMER has no absolute wavelength scale.
            If ``"mean"`` (the default), the wavelengths are shifted to put the
            mean position of the line in the kept exposures at `wavelength`,
            the line being the brightest part of their mean profile within
            `velocity_search` of where the files put it.
            If a velocity, they are shifted to put that velocity,
            on the scale the files give, at `wavelength`.
            If :obj:`None`, the wavelengths are those the files give.
        velocity_search
            How far from where the files put `wavelength` the line is looked
            for, if `velocity_zero` is ``"mean"``.
            The default, 100 kilometers per second, is enough for most files,
            but some are off by as much as 17 columns,
            such as some of the rasters of O V 629.7 angstroms of 1996, 2005,
            and 2007, which need about 200 kilometers per second.
            A wider search reaches more of the other lines in the window,
            and takes one which is brighter for the line,
            as it would take N V 1242.8 angstroms, 18 columns away,
            for Fe XII 1242.0 angstroms.
        axis_wavelength
            The logical axis corresponding to changes in wavelength.
        axis_detector_x
            The logical axis of the exposures.
        axis_detector_y
            The logical axis corresponding to the position along the slit.
        directory
            The directory to place the downloaded files in.
            If :obj:`None` (the default), :data:`soho.directory_default` is used.
        overwrite
            Boolean flag controlling whether to download files which are
            already in `directory`.
        num_retry
            The number of times to try to connect to the servers.
        """
        found = urls(time_start, time_stop, num_retry=num_retry)
        paths = download(
            found,
            directory=directory,
            overwrite=overwrite,
            num_retry=num_retry,
        )
        return cls.from_level1(
            path=paths,
            wavelength=wavelength,
            order=order,
            time_start=time_start,
            time_stop=time_stop,
            timedelta=timedelta,
            slit=slit,
            velocity_zero=velocity_zero,
            velocity_search=velocity_search,
            axis_wavelength=axis_wavelength,
            axis_detector_x=axis_detector_x,
            axis_detector_y=axis_detector_y,
        )

    def _radiance_aligned(self) -> np.ndarray:
        """
        The radiances as a plain array, along the exposures, the slit, and
        wavelength, in the unit of the level-1 files.
        """
        axes = (self.axis_detector_x, self.axis_detector_y, self.axis_wavelength)
        outputs = typing.cast(na.ScalarArray, self.outputs)
        aligned = typing.cast(u.Quantity, outputs.ndarray_aligned(axes))
        return np.asarray(aligned.to_value(_unit_radiance), dtype=float)

    def _with_radiance(self, radiance: np.ndarray) -> "SpectrographObservation":
        """
        A copy with new radiances, given as by :meth:`_radiance_aligned`.

        Parameters
        ----------
        radiance
            The radiances, along the exposures, the slit, and wavelength.
        """
        axes = (self.axis_detector_x, self.axis_detector_y, self.axis_wavelength)
        outputs = na.ScalarArray(radiance << _unit_radiance, axes=axes)
        return dataclasses.replace(self, outputs=outputs)

    def _hours(self) -> np.ndarray:
        """
        The middle of each exposure, its start plus half of its exposure time,
        :attr:`timedelta`, in hours from the middle of the first,
        from the starts of the exposures which :meth:`from_level1` gives as the
        times.

        The start of the next exposure would put the middle of an exposure in
        the middle of the time before the next one, such as a gap in the
        sequence.
        """
        axis_x = self.axis_detector_x
        time = typing.cast(na.ScalarArray, self.inputs.time)
        vertices = astropy.time.Time(time.ndarray_aligned((axis_x,)))
        since = np.asarray((vertices - vertices[0]).to_value(u.hr), dtype=float)
        start = since[:~0]
        timedelta = typing.cast(na.ScalarArray, na.as_named_array(self.timedelta))
        timedelta = u.Quantity(timedelta.ndarray_aligned((axis_x,)))
        exposure = np.asarray(timedelta.to_value(u.hr), dtype=float)
        middle = start + np.broadcast_to(exposure, start.shape) / 2
        return middle - middle[0]

    def _band(self, band: float) -> None | _Band:
        """
        The spectra over which the line is measured within a band around zero
        velocity, or :obj:`None` if no column is in the band,
        or the mean profile has no peak inside it.

        The spectra are measured on one set of columns, the mean of those of
        the pixels, whose wavelengths differ by a shift alone.
        They are cut to the band and as many columns on each side as a
        shift of twice the band, and the columns with no data in any pixel,
        the dead columns of the detector, are filled by interpolation.

        Parameters
        ----------
        band
            The half width of the band, in kilometers per second.
        """
        axes = (self.axis_detector_x, self.axis_detector_y, self.axis_wavelength)
        common, below = self._wavelength_common()
        rest = u.Quantity(self.inputs.wavelength_rest).to(u.AA)
        equivalencies = u.doppler_optical(rest)
        unit = u.km / u.s
        middles = (common[1:] + common[:~0]) / 2 << u.AA
        velocity = np.asarray(middles.to_value(unit, equivalencies=equivalencies))
        # the optical Doppler velocity changes in proportion to the wavelength
        offset = (rest + (below << u.AA)).to_value(unit, equivalencies=equivalencies)
        offset = np.asarray(offset, dtype=float)
        step = float(np.mean(np.diff(velocity)))

        inside = np.flatnonzero(np.abs(velocity) <= band)
        if not inside.size:
            return None
        margin = int(np.ceil(2 * band / abs(step))) + 2
        start = max(int(inside[0]) - margin, 0)
        stop = min(int(inside[~0]) + margin + 1, velocity.size)
        outputs = self.outputs[{self.axis_wavelength: slice(start, stop)}]
        outputs = typing.cast(na.ScalarArray, outputs)
        radiance = typing.cast(u.Quantity, outputs.ndarray_aligned(axes))
        radiance = np.asarray(radiance.to_value(_unit_radiance), dtype=float)
        velocity = velocity[start:stop]
        result = _Band(
            cube=_fill_dead_columns(radiance),
            offset=offset,
            velocity=velocity,
            in_band=np.abs(velocity) <= band,
            step=step,
        )

        # the line has to make a peak of the mean profile inside the band
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            profile = np.nanmean(result.aligned(), axis=(0, 1))[result.in_band]
        if not np.any(np.isfinite(profile)):
            return None
        peak = int(np.nanargmax(profile))
        if peak == 0 or peak == profile.size - 1:
            return None
        return result

    def _wavelength_common(self) -> tuple[np.ndarray, np.ndarray]:
        """
        The edges of the columns in wavelength, in angstroms, which are the
        mean of those of the pixels,
        and how far, in angstroms, the wavelengths of each pixel lie below
        them, along the exposures and the slit,
        with one element along those the wavelengths do not change along.

        The wavelengths of each pixel are the mean of those of its corners,
        and those of the pixels differ by a shift alone,
        so the mean is found from the first edge of each.
        """
        axis_x = self.axis_detector_x
        axis_y = self.axis_detector_y
        axis_wavelength = self.axis_wavelength
        wavelength = typing.cast(
            na.ScalarArray, na.as_named_array(self.inputs.wavelength)
        )
        corner = {axis: 0 for axis in (axis_x, axis_y) if axis in wavelength.shape}
        first = wavelength[{axis_wavelength: 0}].cell_centers((axis_x, axis_y))
        first = typing.cast(na.ScalarArray, first)
        first = u.Quantity(first.ndarray_aligned((axis_x, axis_y))).to_value(u.AA)
        first = np.asarray(first, dtype=float)
        one = typing.cast(na.ScalarArray, wavelength[corner])
        one = u.Quantity(one.ndarray_aligned((axis_wavelength,))).to_value(u.AA)
        one = np.asarray(one, dtype=float)
        mean = float(np.mean(first))
        common = one - one[0] + mean
        return common, mean - first

    def _with_shift(self, shift: np.ndarray, axis: str) -> "SpectrographObservation":
        """
        A copy with the wavelengths of each exposure, or of each row of the
        slit, moved toward the red to move its line toward the blue by a
        Doppler velocity, with the move added to :attr:`shift_wavelength`.

        The wavelengths are given at the corners of the pixels,
        so they are moved there by the shifts of the pixels on either side
        interpolated halfway between them, and extrapolated at the ends,
        and each pixel is moved by the mean of the moves of its corners,
        as :func:`_moves` finds them,
        which is its own shift where the shifts change in proportion to the
        exposure or the row, as a trend or a tilt does,
        and differs from it by less than a thousandth of the drift of two
        hours over the minute or so between exposures;
        the methods measure what they remove as moved so.

        Parameters
        ----------
        shift
            The Doppler velocity, in kilometers per second, by which the line
            of each exposure, or of each row, is moved toward the blue.
        axis
            The axis along which `shift` is given,
            :attr:`axis_detector_x` or :attr:`axis_detector_y`.
        """
        corners, pixels = _moves(shift)
        rest = u.Quantity(self.inputs.wavelength_rest).to(u.AA)
        equivalencies = u.doppler_optical(rest)

        def wavelength(velocity: np.ndarray) -> na.ScalarArray:
            """The move in wavelength of a move of the line by a velocity, in km/s."""
            moved = u.Quantity(velocity, u.km / u.s).to(
                u.AA, equivalencies=equivalencies
            )
            # the optical Doppler velocity changes in proportion to the wavelength
            return na.ScalarArray(moved - rest, axes=axis)

        inputs = dataclasses.replace(
            self.inputs,
            wavelength=self.inputs.wavelength - wavelength(corners),
        )
        return dataclasses.replace(
            self,
            inputs=inputs,
            shift_wavelength=wavelength(pixels) + self.shift_wavelength,
        )

    def regrid_wavelength(self) -> "SpectrographObservation":
        """
        Resample the spectrum of each pixel onto one set of wavelengths,
        the mean of those of the pixels,
        for what needs every pixel on the same columns,
        such as a centroid within a band cut at fixed velocities,
        once :meth:`remove_drift`, :meth:`remove_trend`, or
        :meth:`remove_tilt` have moved the wavelengths of each exposure,
        or of each row of the slit.

        The wavelengths of a pixel are the mean of those of its corners,
        and those of the pixels differ by a shift alone,
        so the radiance of each column goes into the two columns it overlaps
        once shifted, which keeps the total radiance of each spectrum away from
        its ends and from its columns with no data,
        but adds as much as a quarter of a column squared to the variance of a
        line, and a sixth on average,
        which is why the corrections move the wavelengths instead,
        and all of them are resampled here once.
        A column which takes radiance from beyond the ends of the spectrum has
        no data once resampled,
        and a shift of a whole number of columns takes nothing from the next
        one.
        The columns with no data in any pixel, the dead columns of the
        detector, are filled by interpolation for the resampling,
        so the columns beside them keep their data,
        and each has no data again in the column which takes the larger part
        of its radiance from it.
        :attr:`shift_wavelength` is kept, since the wavelengths of the files of
        each pixel, resampled as its spectrum is, are still the wavelengths
        plus it.

        If the wavelengths are already the same in every pixel,
        the observation is returned as it is.
        """
        wavelength = typing.cast(
            na.ScalarArray, na.as_named_array(self.inputs.wavelength)
        )
        axis_wavelength = self.axis_wavelength
        if not {self.axis_detector_x, self.axis_detector_y} & set(wavelength.shape):
            return self
        common, below = self._wavelength_common()
        dispersion = float(np.mean(np.diff(common)))
        # how many columns toward the start of the spectrum each pixel moves
        radiance = _shift_spectra(self._radiance_aligned(), below / dispersion)
        inputs = dataclasses.replace(
            self.inputs,
            wavelength=na.ScalarArray(common << u.AA, axes=axis_wavelength),
        )
        return dataclasses.replace(self._with_radiance(radiance), inputs=inputs)

    def remove_bad_steps(
        self,
        ratio_max: float = 2,
        ratio_min: float = 0.3,
        width: int = 9,
    ) -> "SpectrographObservation":
        """
        Replace each bad raster step by the mean of the nearest good steps on
        either side.

        A step is bad if the total radiance of its exposure is more than
        `ratio_max` times, or less than `ratio_min` times, the median of the
        `width` exposures around it,
        as when the detector loses part of an exposure.

        Parameters
        ----------
        ratio_max
            The largest ratio of a good step to the median around it.
        ratio_min
            The smallest ratio of a good step to the median around it.
        width
            The number of exposures the median is taken over.
        """
        radiance = self._radiance_aligned()
        with warnings.catch_warnings():
            # exposures with no data have no total
            warnings.simplefilter("ignore", RuntimeWarning)
            total = np.nansum(radiance, axis=(1, 2))
            half = width // 2
            reference = np.array(
                [
                    np.median(total[max(i - half, 0) : i + half + 1])
                    for i in range(len(total))
                ]
            )
        bad = (total > ratio_max * reference) | (total < ratio_min * reference)
        good = np.flatnonzero(~bad)
        repaired = radiance.copy()
        for i in np.flatnonzero(bad):
            near = good[good < i][-1:].tolist() + good[good > i][:1].tolist()
            if near:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    repaired[i] = np.nanmean(radiance[near], axis=0)
        return self._with_radiance(repaired)

    def trim_slit(self, fraction: float = 0.05) -> "SpectrographObservation":
        """
        Leave out the rows of the detector beyond the ends of the slit,
        keeping the longest run of rows whose total radiance is more than
        `fraction` of the median of the rows which have any.

        Parameters
        ----------
        fraction
            The least total radiance of a row which is kept,
            relative to the median of the rows.
        """
        radiance = self._radiance_aligned()
        total = np.nansum(radiance, axis=(0, 2))
        positive = total[total > 0]
        if not positive.size:
            return self
        lit = total > fraction * np.median(positive)
        best = (0, 0)
        start = None
        for i, value in enumerate(np.append(lit, False)):
            if value and start is None:
                start = i
            elif not value and start is not None:
                if i - start > best[1] - best[0]:
                    best = (start, i)
                start = None
        trimmed = self[{self.axis_detector_y: slice(*best)}]
        return typing.cast("SpectrographObservation", trimmed)

    def remove_stripes(
        self,
        fraction_sun: float = 0.3,
        num_min: int = 20,
        size: int = 15,
        gain_min: float = 0.7,
        gain_max: float = 1.3,
    ) -> "SpectrographObservation":
        """
        Divide each row of the slit by its gain,
        which removes the stripes fixed to the position along the slit
        that some rasters have, such as the scans of the polar coronal holes.

        The gain of a row is the median radiance of the Sun in that row,
        over the exposures, relative to a running median of it along the
        slit.
        A pixel is on the Sun if its radiance is more than `fraction_sun` of
        the 95th percentile of the radiances.
        A row with too few pixels on the Sun keeps a gain of one, and if too
        few rows have enough, the radiances are left as they are.

        Parameters
        ----------
        fraction_sun
            The least radiance of a pixel on the Sun,
            relative to the 95th percentile of the radiances.
        num_min
            The least number of pixels on the Sun a row needs for its gain.
        size
            The number of rows the running median is taken over.
        gain_min
            The smallest gain of a row.
        gain_max
            The largest gain of a row.
        """
        radiance = self._radiance_aligned()
        total = np.nansum(radiance, axis=~0)
        sun = total > fraction_sun * np.percentile(total, 95)
        rows = np.full(total.shape[1], np.nan)
        for j in range(total.shape[1]):
            if sun[:, j].sum() >= num_min:
                rows[j] = np.median(total[sun[:, j], j])
        valid = np.isfinite(rows)
        if valid.sum() < 2 * size:
            return self
        filled = np.interp(np.arange(len(rows)), np.flatnonzero(valid), rows[valid])
        smooth = scipy.ndimage.median_filter(filled, size=size, mode="nearest")
        gain = np.where(valid, np.clip(filled / smooth, gain_min, gain_max), 1)
        return self._with_radiance(radiance / gain[np.newaxis, :, np.newaxis])

    def remove_tilt(
        self,
        velocity_band: u.Quantity = 40 * u.km / u.s,
        fraction_bright: float = 0.2,
        num_min: int = 10,
        tolerance: u.Quantity = 0.01 * u.km / u.s,
        num_iteration: int = 10,
    ) -> "SpectrographObservation":
        """
        Move the wavelengths of each row of the slit to remove a tilt of the
        spectrum along the slit:
        a shift of the line which changes in proportion to the position
        along the slit.

        The tilt is measured from the line itself,
        which has to lie within `velocity_band` of zero velocity,
        as :meth:`from_level1` puts it by default.
        The centroid of the line within `velocity_band` of zero is found in
        each bright pixel,
        the pixels are divided into eight runs of exposures by eight runs of
        rows of the slit,
        and a plane in time and position along the slit is fitted by least
        squares to the median centroid of each block,
        and fitted again without the blocks more than four robust standard
        deviations from it.
        The tilt is the slope of the plane along the slit.
        A bright feature of the Sun holds many of the bright pixels of the
        rows it crosses, and so pulls their medians,
        but it pulls the medians of few blocks,
        and the plane is fitted to blocks from all over the raster.
        The wavelengths of each row are then moved by the tilt,
        a straight line,
        which is zero at the middle of the rows weighted by their radiance
        in the band, so that the mean profile of the line,
        whose centroid :meth:`from_level1` puts at zero, does not move.
        A centroid within a band is pulled toward the middle of the band,
        by the wings of the line beyond it and by the continuum under it,
        which makes a tilt measure as little as a third of itself,
        so the tilt removed is the one which leaves no tilt in the centroids
        of the spectra once it is removed,
        found by the secant method.
        The search steps only while the centroids respond to the tilt as
        those of a line do, it goes no further than a change of twice
        `velocity_band` from one end of the rows it measures to the other,
        and the tilt removed is the one which measured least of those tried.
        The spectra are measured on one set of columns,
        onto which they are resampled for the measurement only,
        and the columns with no data in any pixel, the dead columns of the
        detector, are filled by interpolation for the measurement only too.

        If the mean profile has no peak within the band,
        or the blocks with enough bright pixels lie in fewer than two runs of
        rows,
        or the tilt measures less than `tolerance` to begin with,
        the observation is returned as it is.

        This assumes that the Sun itself has no gradient of the shift of the
        line along the slit, once it is averaged over the exposures.
        That holds in the quiet Sun on the disk,
        where O V 629.7 angstroms tilts by as much as 20 kilometers per second
        from one end of a 120-arcsecond slit to the other in some rasters,
        and Si II 1260.4 angstroms, a cooler line in the same window,
        tilts alike, which shows that the tilt is instrumental.
        It does not hold in active regions, whose flows it would remove,
        nor near the limb, where the shift of a transition-region line changes
        with the distance from the center of the disk.
        A curvature of the spectrum along the slit is not removed,
        since the curvatures of O V seen in the quiet Sun are not seen in
        Si II, and so are not known to be instrumental.

        The radiances are not resampled,
        which would add as much as a quarter of a column squared to the
        variance of a line each time:
        the wavelengths of each row are moved by the tilt instead,
        and :attr:`shift_wavelength` records the move along the slit,
        so the wavelengths then differ from one row to the next.
        Resample the spectra onto one set of wavelengths with
        :meth:`regrid_wavelength`, once, after the other corrections,
        for what needs every pixel on the same columns,
        such as a centroid within a band cut at fixed velocities,
        which a column would otherwise cross the edge of from one pixel to
        the next.

        .. versionchanged:: 0.4.0
            The tilt is the slope of a plane through the median centroids of
            blocks of exposures and rows,
            in place of a straight line through the median centroids of the
            rows, so `num_min` counts the bright pixels of a block rather than
            of a row,
            and the wavelengths of each row are moved in place of shifting
            its radiances.

        Parameters
        ----------
        velocity_band
            The half width of the band around zero velocity
            over which the centroid of the line is found.
        fraction_bright
            The least radiance of a bright pixel over the band,
            relative to the 95th percentile of those radiances.
        num_min
            The least number of bright pixels in a block for its median.
        tolerance
            How small the change of the centroids from one end of the rows
            measured to the other has to be once the tilt is removed.
        num_iteration
            The most times the tilt is measured again, after it is first
            measured as the spectra are.
        """
        band = float(typing.cast(float, velocity_band.to_value(u.km / u.s)))

        # The tilt is measured on the band alone, with as many columns on
        # each side as the largest shift the search can make.
        measurement = self._band(band)
        if measurement is None:
            return self

        shift = _remove_line(
            band=measurement,
            along_exposures=False,
            coordinate=np.arange(measurement.cube.shape[1], dtype=float),
            other=self._hours(),
            span_min=0,
            velocity_band=band,
            fraction_bright=fraction_bright,
            num_min=num_min,
            tolerance=float(typing.cast(float, tolerance.to_value(u.km / u.s))),
            num_iteration=num_iteration,
        )
        if shift is None:
            return self
        return self._with_shift(shift, self.axis_detector_y)

    def remove_drift(
        self,
        period_min: u.Quantity = 1.75 * u.hr,
        period_max: u.Quantity = 2.5 * u.hr,
        num_period: int = 76,
        span_min: u.Quantity = 4 * u.hr,
        velocity_band: u.Quantity = 40 * u.km / u.s,
        fraction_bright: float = 0.2,
        num_min: int = 10,
        tolerance: u.Quantity = 0.01 * u.km / u.s,
        num_iteration: int = 10,
    ) -> "SpectrographObservation":
        """
        Move the wavelengths of each exposure to remove a periodic drift of the
        spectrum with time:
        a shift of the line, the same all along the slit,
        which rises and falls as a sinusoid of a period of about two hours.

        The drift of SUMER changes with its temperature,
        with a period of about two hours and about 0.7 of a column from peak
        to valley, as the
        `pages of the instrument <https://www2.mps.mpg.de/projects/soho/sumer/text/webluca/ch_inst.html>`_
        at the Max Planck Institute for Solar System Research describe.
        In the scans of the polar coronal holes of 1996 August and
        September, eight hours each, the median shift of O V 629.7 angstroms
        in each exposure rises and falls by 1.2 to 1.9 kilometers per second
        on either side of a straight line, with periods of 2.0 to 2.25 hours,
        and a single sinusoid of 2.1 hours keeps its phase from one scan to
        the next over two days,
        whichever corner of the Sun they point at,
        which shows that the drift is instrumental.

        The drift is measured from the line itself,
        which has to lie within `velocity_band` of zero velocity,
        as :meth:`from_level1` puts it by default.
        In each exposure, the centroid of the line within `velocity_band` of
        zero is found in each bright pixel,
        and a straight line in time plus a sinusoid is fitted to the medians
        of the exposures, for each of `num_period` periods from `period_min`
        to `period_max`, keeping the period which fits best.
        The wavelengths of each exposure are then moved by the sinusoid alone,
        less its mean weighted by the radiance of the exposures in the band,
        so that the mean profile of the line,
        whose centroid :meth:`from_level1` puts at zero, does not move;
        the straight line, and any other change of the line with time or
        along the raster, is kept,
        so remove the straight line afterward with :meth:`remove_trend`
        where it is instrumental.
        As in :meth:`remove_tilt`, a centroid within a band measures as
        little as a third of a shift,
        so the drift removed is the sinusoid whose amplitude leaves none of it
        in the centroids of the spectra once it is removed,
        found by the secant method,
        and the search steps only while the centroids respond to the
        amplitude as those of a line do,
        it goes no further than an amplitude of `velocity_band`,
        and the amplitude removed is the one which measured least of those
        tried.
        The spectra are measured on one set of columns,
        onto which they are resampled for the measurement only,
        and the columns with no data in any pixel, the dead columns of the
        detector, are filled by interpolation for the measurement only too.

        If the exposures whose centroids are measured span less than
        `span_min`, too few periods to tell a sinusoid from a curve,
        such as the change of the line toward the limb in a scan which leaves
        the disk,
        or the mean profile has no peak within the band,
        or fewer than five exposures have enough bright pixels,
        or the period which fits best is the shortest or the longest tried,
        of three or more, so that the periods tried do not bound it,
        or the sinusoid measures less than `tolerance` to begin with,
        the observation is returned as it is.

        This assumes that the Sun itself has no such periodic shift of the
        line, once it is averaged along the slit.

        The radiances are not resampled,
        which would add as much as a quarter of a column squared to the
        variance of a line each time:
        the wavelengths of each exposure are moved by the drift instead,
        and :attr:`shift_wavelength` records the move along the exposures,
        so the wavelengths then differ from one exposure to the next.
        Resample the spectra onto one set of wavelengths with
        :meth:`regrid_wavelength`, once, after the other corrections,
        for what needs every pixel on the same columns,
        such as a centroid within a band cut at fixed velocities,
        which a column would otherwise cross the edge of from one pixel to
        the next.

        Parameters
        ----------
        period_min
            The shortest period of the sinusoid.
        period_max
            The longest period of the sinusoid.
        num_period
            The number of periods tried, evenly spaced from `period_min` to
            `period_max`.
        span_min
            The least time from the first exposure whose centroid is measured
            to the last.
        velocity_band
            The half width of the band around zero velocity
            over which the centroid of the line is found.
        fraction_bright
            The least radiance of a bright pixel over the band,
            relative to the 95th percentile of those radiances.
        num_min
            The least number of bright pixels in an exposure for its median.
        tolerance
            How small the amplitude of the sinusoid in the centroids has to be
            once the drift is removed.
        num_iteration
            The most times the drift is measured again, after it is first
            measured as the spectra are.
        """
        band = float(typing.cast(float, velocity_band.to_value(u.km / u.s)))
        change_min = float(typing.cast(float, tolerance.to_value(u.km / u.s)))
        hours_min = float(typing.cast(float, span_min.to_value(u.hr)))
        periods = np.linspace(
            float(typing.cast(float, period_min.to_value(u.hr))),
            float(typing.cast(float, period_max.to_value(u.hr))),
            num_period,
        )
        hours = self._hours()

        # The drift is measured on the band alone, with as many columns on
        # each side as the largest shift the search can make.
        measurement = self._band(band)
        if measurement is None:
            return self

        def centroids(shift: np.ndarray) -> np.ndarray:
            """
            The centroid of each exposure, with its line moved by a shift,
            in km/s, as :meth:`_with_shift` would move it.
            """
            _, moved = _moves(shift)
            return _centroids_exposures(
                radiance=measurement.aligned(moved[:, np.newaxis]),
                velocity=measurement.velocity,
                velocity_band=band,
                fraction_bright=fraction_bright,
                num_min=num_min,
            )

        centroid = centroids(np.zeros_like(hours))
        finite = np.isfinite(centroid)
        if np.count_nonzero(finite) < _num_sinusoid:
            return self
        if np.ptp(hours[finite]) < hours_min:
            return self
        period, coefficients = _sinusoid(hours[finite], centroid[finite], periods)
        if periods.size > 2 and period in (periods[0], periods[~0]):
            return self
        amplitude_first = float(np.hypot(*coefficients))
        if amplitude_first < change_min:
            return self

        # The sinusoid of unit amplitude, zero on average weighted by the
        # radiance of the exposures in the band, which keeps the mean profile
        # where it is.
        direction = coefficients / amplitude_first
        shape = _design_sinusoid(hours, period)[:, 2:] @ direction
        aligned = measurement.aligned()
        weight = np.nansum(aligned[..., measurement.in_band], axis=(1, 2))
        shape = shape - np.sum(weight * shape) / np.sum(weight)

        def measured(amplitude: float) -> float:
            """
            The amplitude of the sinusoid first measured in the centroids,
            with the line moved by a sinusoid of an amplitude, in km/s.
            """
            centroid = centroids(amplitude * shape)
            finite = np.isfinite(centroid)
            if np.count_nonzero(finite) < _num_sinusoid:
                return np.nan
            fitted = _sinusoid_coefficients(hours[finite], centroid[finite], period)
            return float(fitted @ direction)

        best = _secant(
            measure=measured,
            measured_first=amplitude_first,
            limit=band,
            tolerance=change_min,
            num_iteration=num_iteration,
        )
        if best == 0:
            return self
        return self._with_shift(best * shape, self.axis_detector_x)

    def remove_trend(
        self,
        span_min: u.Quantity = 0.5 * u.hr,
        velocity_band: u.Quantity = 40 * u.km / u.s,
        fraction_bright: float = 0.2,
        num_min: int = 10,
        tolerance: u.Quantity = 0.01 * u.km / u.s,
        num_iteration: int = 10,
    ) -> "SpectrographObservation":
        """
        Move the wavelengths of each exposure to remove a trend of the spectrum
        with time:
        a shift of the line, the same all along the slit,
        which changes in proportion to the time.

        Besides the periodic drift which :meth:`remove_drift` removes,
        the line drifts steadily through a pass.
        In the 24 passes of the quiet Sun, coronal holes and filaments on the
        disk which last 0.7 hours or more,
        the shift of O V 629.7 angstroms changes by 0.9 to 7.6 kilometers per
        second from the start to the end of 21 of them,
        while the rotation of the Sun changes it by no more than
        0.6 kilometers per second across their rasters.
        Rasters which step across the Sun in opposite directions,
        one after the other, change the same way,
        as on 1996 April 3 and 2005 October 7,
        so the trend goes with the time and not with the place on the Sun,
        which shows that it is instrumental,
        and the line also changes by 2.0 kilometers per second through the
        five hours of the sequence of 1997 April 23,
        which moves the slit less than 50 arcseconds.

        The trend is measured and removed as :meth:`remove_tilt` measures and
        removes a tilt, with the exposures in place of the rows of the slit,
        and the middle of each exposure in time in place of the position
        along the slit:
        the trend is the slope in time of the plane fitted to the median
        centroid of the line within `velocity_band` of zero in the bright
        pixels of each block of exposures and rows,
        and the wavelengths of each exposure are moved by it,
        zero at the middle of the exposures weighted by their radiance in the
        band, so that the mean profile of the line does not move.
        The median of each exposure would follow a bright feature of the Sun
        as the slit steps across it.
        In the 24 passes of the quiet Sun, coronal holes and filaments on the
        disk which last half an hour or more,
        the trends which the plane measures within the band on the two halves
        of the slit differ by 2.3 kilometers per second rms,
        against 2.9 for straight lines through the medians of the exposures,
        and by 3.1 against 4.3 in the 8 of them whose slit has 41 to 54 rows.
        The trend removed is the one which leaves none in the centroids of
        the spectra once it is removed,
        found by the secant method, which stops as that of
        :meth:`remove_tilt` does,
        going no further than a change of twice `velocity_band` across the
        exposures measured.
        Any other change of the line with time, such as the periodic drift,
        is kept, so remove that first,
        to keep it out of the straight line.

        If the runs of exposures with a block with enough bright pixels span
        less than `span_min`, from the middle of the first exposure of the
        first run to the middle of the last exposure of the last run,
        or the mean profile has no peak within the band,
        or the blocks with enough bright pixels lie in fewer than two runs of
        exposures,
        or the trend measures less than `tolerance` to begin with,
        the observation is returned as it is.
        In the passes of the quiet Sun which last 0.05 to 0.4 hours,
        the Sun itself scatters the median shifts of the exposures enough
        that a straight line fitted to them is uncertain by about one
        kilometer per second over the pass,
        comparable to what the periodic drift can change the line by in so
        short a time, so it would remove as much of the Sun as of the
        instrument.

        This assumes that the Sun itself has no gradient of the shift of the
        line along the raster, once it is averaged along the slit,
        besides that of its rotation, which is removed with the trend:
        about 0.2 kilometers per second per 100 arcseconds from east to west,
        near the center of the disk.
        It does not hold near the limb:
        in the scans of the polar coronal holes of 1996, the line mostly goes
        to the blue, by as much as 12 kilometers per second,
        as the slit steps out toward the limb, and to the red as it steps in,
        as the shift of a transition-region line changes with the distance
        from the center of the disk.

        The radiances are not resampled,
        which would add as much as a quarter of a column squared to the
        variance of a line each time:
        the wavelengths of each exposure are moved by the trend instead,
        and :attr:`shift_wavelength` records the move along the exposures,
        so the wavelengths then differ from one exposure to the next.
        Resample the spectra onto one set of wavelengths with
        :meth:`regrid_wavelength`, once, after the other corrections,
        for what needs every pixel on the same columns,
        such as a centroid within a band cut at fixed velocities,
        which a column would otherwise cross the edge of from one pixel to
        the next.

        Parameters
        ----------
        span_min
            The least time spanned by the runs of exposures with a block
            with enough bright pixels.
        velocity_band
            The half width of the band around zero velocity
            over which the centroid of the line is found.
        fraction_bright
            The least radiance of a bright pixel over the band,
            relative to the 95th percentile of those radiances.
        num_min
            The least number of bright pixels in a block for its median.
        tolerance
            How small the change of the centroids from the first exposure
            measured to the last has to be once the trend is removed.
        num_iteration
            The most times the trend is measured again, after it is first
            measured as the spectra are.
        """
        band = float(typing.cast(float, velocity_band.to_value(u.km / u.s)))

        # The trend is measured on the band alone, with as many columns on
        # each side as the largest shift the search can make.
        measurement = self._band(band)
        if measurement is None:
            return self

        # the exposures take the place of the rows of the slit
        shift = _remove_line(
            band=measurement,
            along_exposures=True,
            coordinate=self._hours(),
            other=np.arange(measurement.cube.shape[1], dtype=float),
            span_min=float(typing.cast(float, span_min.to_value(u.hr))),
            velocity_band=band,
            fraction_bright=fraction_bright,
            num_min=num_min,
            tolerance=float(typing.cast(float, tolerance.to_value(u.km / u.s))),
            num_iteration=num_iteration,
        )
        if shift is None:
            return self
        return self._with_shift(shift, self.axis_detector_x)

    def show(
        self,
        ax: None | matplotlib.axes.Axes = None,
        cax: None | matplotlib.axes.Axes = None,
        norm: None | Callable = None,
        vmin: None | float | u.Quantity | na.AbstractScalar = None,
        vmax: None | float | u.Quantity | na.AbstractScalar = None,
        velocity_min: u.Quantity = -100 * u.km / u.s,
        velocity_max: u.Quantity = +100 * u.km / u.s,
        cbar_fraction: float = 0.1,
    ) -> matplotlib.axes.Axes:
        """
        Display the exposures of a raster as a false-color image,
        whose hue is the Doppler velocity
        and whose brightness is the radiance,
        as :meth:`iris.sg.SpectrographObservation.show` does.

        Columns which an exposure did not read out are shown as zero.
        Spectra whose wavelengths :meth:`remove_drift`, :meth:`remove_trend`,
        or :meth:`remove_tilt` moved are shown resampled onto one set of
        wavelengths, as :meth:`regrid_wavelength` resamples them.

        Parameters
        ----------
        ax
            The :mod:`matplotlib` axes on which to plot the image.
            If :obj:`None`, a new figure is created.
        cax
            The axes on which to plot the colorbar.
            If :obj:`None`, space is stolen from `ax` to create a new set of axes.
        norm
            The normalization method used to scale data into the range [0, 1]
            before mapping to colors.
        vmin
            The minimum value of the data range.
            If :obj:`None`, zero is used.
        vmax
            The maximum value of the data range.
            If :obj:`None`, the 99.5th percentile of each wavelength is used,
            or the largest of them for a wavelength with no data.
        velocity_min
            The minimum Doppler velocity of the data range.
        velocity_max
            The maximum Doppler velocity of the data range.
        cbar_fraction
            The fraction of the space to use for the colorbar axes if `cax`
            is :obj:`None`.

        Raises
        ------
        ValueError
            If the slit stood still between two exposures,
            as in a sequence which is a series in time rather than a raster,
            or moved along itself.
        """
        regridded = self.regrid_wavelength()
        if regridded is not self:
            return regridded.show(
                ax=ax,
                cax=cax,
                norm=norm,
                vmin=vmin,
                vmax=vmax,
                velocity_min=velocity_min,
                velocity_max=velocity_max,
                cbar_fraction=cbar_fraction,
            )

        axis_wavelength = self.axis_wavelength
        axis_x = self.axis_detector_x
        axis_y = self.axis_detector_y

        # Each step of a raster crosses the slit,
        # whichever way the roll of the instrument turned them both.
        position = self.inputs.position
        slit = position[{axis_x: 0, axis_y: 1}] - position[{axis_x: 0, axis_y: 0}]
        slit = typing.cast(na.Cartesian2dVectorArray, slit)
        step_x = _diff(position.x, axis=axis_x)
        step_y = _diff(position.y, axis=axis_x)
        across = step_x * slit.y - step_y * slit.x
        if np.any(across == 0 * u.arcsec**2):
            raise ValueError(
                "The slit stood still between exposures, or moved along itself, "
                "so they are not a raster."
            )

        outputs = self.outputs.copy()
        outputs[~np.isfinite(outputs)] = 0 * _unit_radiance

        wavelength_rest = na.as_named_array(self.inputs.wavelength_rest)
        wavelength_center = typing.cast(na.AbstractScalarArray, wavelength_rest).ndarray

        if ax is None:
            fig, ax = plt.subplots(
                figsize=(8, 8),
                constrained_layout=True,
            )
        ax = typing.cast(matplotlib.axes.Axes, ax)

        if cax is None:
            divider = make_axes_locatable(ax)
            cax = divider.append_axes(
                position="right",
                size=f"{cbar_fraction * 100}%",
                pad=1,
            )
        cax = typing.cast(matplotlib.axes.Axes, cax)

        if vmin is None:
            vmin = 0 * _unit_radiance

        if vmax is None:
            percentile = _nanpercentile(outputs, q=99.5, axis=(axis_x, axis_y))
            # A wavelength with no data would be scaled by zero.
            zero = u.Quantity(0, _unit_radiance)
            largest = typing.cast(u.Quantity, percentile.ndarray).max()
            if not largest > zero:
                largest = u.Quantity(1, _unit_radiance)
            vmax = _where(percentile > zero, percentile, largest)

        # The velocities of the inputs are optical, c (w / w0 - 1).
        equivalencies = u.doppler_optical(wavelength_center)

        # Recent versions of astropy annotate what quantity_support returns as
        # something which cannot be used in a with statement, though it can.
        support = typing.cast(
            contextlib.AbstractContextManager,
            astropy.visualization.quantity_support(),
        )
        with support:
            cax_twin = cax.twinx()
            colorbar = na.plt.rgbmesh(
                self.inputs.velocity,
                self.inputs.position.x,
                self.inputs.position.y,
                C=outputs,
                axis_wavelength=axis_wavelength,
                ax=ax,
                vmin=vmin,
                vmax=vmax,
                norm=norm,
                wavelength_min=velocity_min,
                wavelength_max=velocity_max,
            )
            na.plt.pcolormesh(
                colorbar.inputs.x,
                colorbar.inputs.y.to(u.AA, equivalencies=equivalencies),
                C=colorbar.outputs,
                axis_rgb=axis_wavelength,
                ax=cax,
            )
            na.plt.pcolormesh(
                C=colorbar,
                axis_rgb=axis_wavelength,
                ax=cax_twin,
            )

            time = typing.cast(
                np.ndarray, astropy.time.Time(self.inputs.time.ndarray).isot
            )
            ax.set_title(f"{time[0]} to {time[~0]}")
            ax.set_aspect("equal")
            ax.set_xlabel(f"helioprojective $x$ ({ax.get_xlabel()})")
            ax.set_ylabel(f"helioprojective $y$ ({ax.get_ylabel()})")
            # The limits are quantities,
            # which the support for quantities above lets matplotlib take.
            wavelength_min = velocity_min.to(u.AA, equivalencies=equivalencies)
            wavelength_max = velocity_max.to(u.AA, equivalencies=equivalencies)
            cax.set_ylim(
                typing.cast(float, wavelength_min),
                typing.cast(float, wavelength_max),
            )
            cax_twin.set_ylim(
                typing.cast(float, velocity_min),
                typing.cast(float, velocity_max),
            )

        return ax
