Removing SUMER's drift, trend, and tilt
=======================================

The wavelength scale of SUMER moves during an observation,
by a few kilometers per second in Doppler velocity,
which is as much as many of the flows of the quiet Sun.
:class:`~soho.sumer.SpectrographObservation` has three methods which measure
these shifts from the line itself and remove them,
each by fitting a model to the median position of the line:

- :meth:`~soho.sumer.SpectrographObservation.remove_drift` removes a periodic
  drift with time, a sinusoid with a period of about two hours,
  which follows the temperature of the instrument.
- :meth:`~soho.sumer.SpectrographObservation.remove_trend` removes a steady
  trend with time, a straight line from the first exposure to the last.
- :meth:`~soho.sumer.SpectrographObservation.remove_tilt` removes a tilt
  along the slit, a straight line from one end of the slit to the other.

In a raster, the slit steps across the Sun as time passes,
so the drift and the trend change the Dopplergram from one side of the
raster to the other, and the tilt changes it along the slit.
This tutorial removes them, one after another,
from the quiet-Sun raster which SUMER observed near disk center on
1996 September 16 in O V 629.7 angstroms,
and shows the Dopplergram after each.

Load the raster
---------------

Load the raster as the example on the front page does,
and leave out the rows of the detector beyond the ends of the slit with
:meth:`~soho.sumer.SpectrographObservation.trim_slit`.

.. jupyter-execute::

    import numpy as np
    import matplotlib.colors
    import matplotlib.pyplot as plt
    import IPython.display
    import astropy.units as u
    import astropy.visualization
    import named_arrays as na
    import soho

    obs = soho.sumer.open(
        time_start="1996-09-16T16:07",
        time_stop="1996-09-16T22:49",
        wavelength=629.73 * u.AA,
        order=2,
    ).trim_slit()

Measure the Doppler velocity
----------------------------

The shifts are too small to see in the hue of
:meth:`~soho.sumer.SpectrographObservation.show`,
so measure the Doppler velocity of each pixel instead,
as the centroid of the line within 60 kilometers per second of its rest
wavelength.
Leave out the pixels fainter than 5% of the 95th percentile,
whose centroids are mostly noise,
and the pixels with no data in the band, such as those of a dead column.
The methods below move the wavelengths of each exposure or row of the slit
rather than resampling the spectra,
so a column whose middle lies near the edge of the band would fall inside
the band in some pixels and outside it in their neighbours.
Resample the spectra onto one set of wavelengths first, with
:meth:`~soho.sumer.SpectrographObservation.regrid_wavelength`,
which leaves an observation whose wavelengths were never moved as it is.

.. jupyter-execute::

    def dopplergram(
        obs: soho.sumer.SpectrographObservation,
        velocity_band: u.Quantity = 60 * u.km / u.s,
        fraction_faint: float = 0.05,
    ) -> na.AbstractScalar:
        """
        The centroid of the line in each pixel,
        within a band about its rest wavelength.
        """
        obs = obs.regrid_wavelength()
        axis = obs.axis_wavelength
        velocity = obs.inputs.velocity.cell_centers(axis)
        in_band = np.abs(velocity) <= velocity_band
        radiance = np.where(in_band, obs.outputs, 0 * obs.outputs.unit)
        total = np.nansum(radiance, axis=axis)
        centroid = np.nansum(radiance * velocity, axis=axis) / total
        observed = np.all(np.isfinite(obs.outputs) | ~in_band, axis=axis)
        bright = total > fraction_faint * np.percentile(total, 95)
        return np.where(observed & bright, centroid, np.nan)

and a function to plot Dopplergrams side by side,
on a color scale which is red where the Sun moves away from us.

.. jupyter-execute::

    def plot(
        images: dict[str, na.AbstractScalar],
        position: na.Cartesian2dVectorArray,
        limit: u.Quantity,
        label: str,
        nrows: int,
        ncols: int,
    ) -> None:
        """
        Plot each image in a panel of its own,
        on a color scale from -limit to +limit.
        """
        with astropy.visualization.quantity_support():
            fig, axs = plt.subplots(
                nrows=nrows,
                ncols=ncols,
                figsize=(3.3 * ncols + 1, 3.5 * nrows),
                sharex=True,
                sharey=True,
                squeeze=False,
                constrained_layout=True,
            )
            for ax, (name, image) in zip(axs.flat, images.items()):
                mesh = na.plt.pcolormesh(
                    position.x,
                    position.y,
                    C=image,
                    ax=ax,
                    cmap="RdBu_r",
                    vmin=-limit,
                    vmax=+limit,
                )
                ax.set_title(name)
                ax.set_aspect("equal")
                ax.set_facecolor("lightgray")
            for ax in axs[~0]:
                ax.set_xlabel("solar $x$ (arcsec)")
            for ax in axs[:, 0]:
                ax.set_ylabel("solar $y$ (arcsec)")
            fig.colorbar(mesh.ndarray.item(), ax=axs, label=label)

Remove the shifts
-----------------

Remove the drift first, so that the sinusoid stays out of the straight
line which :meth:`~soho.sumer.SpectrographObservation.remove_trend` fits.
Each method returns a new observation,
whose wavelengths are moved, for each exposure or each row of the slit,
by the shift it removes, which
:attr:`~soho.sumer.SpectrographObservation.shift_wavelength` records,
and keeps the mean profile of the line where it was,
so the mean Doppler velocity of the raster does not change.
The spectra themselves are not resampled,
which would widen the line a little each time.

.. jupyter-execute::

    no_drift = obs.remove_drift()
    no_trend = no_drift.remove_trend()
    no_tilt = no_trend.remove_tilt()

    dopplergrams = {
        "as observed": dopplergram(obs),
        "drift removed": dopplergram(no_drift),
        "trend removed too": dopplergram(no_trend),
        "tilt removed too": dopplergram(no_tilt),
    }

    plot(
        images=dopplergrams,
        position=obs.inputs.position,
        limit=10 * u.km / u.s,
        label="Doppler velocity (km/s)",
        nrows=2,
        ncols=2,
    )

The changes are easier to see by flipping from one Dopplergram to the next,
in a movie made with :func:`named_arrays.plt.pcolormovie`.

.. jupyter-execute::

    limit = 10 * u.km / u.s

    fig, ax = plt.subplots(figsize=(5.5, 6.2), layout="compressed")
    ax.set_aspect("equal")
    ax.set_facecolor("lightgray")
    ax.set_xlabel("solar $x$ (arcsec)")
    ax.set_ylabel("solar $y$ (arcsec)")
    fig.colorbar(
        plt.cm.ScalarMappable(
            norm=matplotlib.colors.Normalize(-limit.value, +limit.value),
            cmap="RdBu_r",
        ),
        ax=ax,
        location="top",
        label="Doppler velocity (km/s)",
    )

    # Lay the figure out once, around the first Dopplergram,
    # and keep that layout for every frame, so that the frames do not move.
    na.plt.pcolormesh(
        obs.inputs.position.x,
        obs.inputs.position.y,
        C=dopplergrams["as observed"],
        ax=ax,
        cmap="RdBu_r",
        vmin=-limit,
        vmax=+limit,
    )
    fig.draw_without_rendering()
    fig.set_layout_engine("none")

    movie = na.plt.pcolormovie(
        na.ScalarArray(np.array(list(dopplergrams)), axes="step"),
        obs.inputs.position.x,
        obs.inputs.position.y,
        C=na.stack(list(dopplergrams.values()), axis="step"),
        axis_time="step",
        ax=ax,
        cmap="RdBu_r",
        vmin=-limit,
        vmax=+limit,
        kwargs_animation=dict(interval=1000),
    )
    plt.close(fig)
    IPython.display.HTML(movie.to_jshtml(default_mode="loop"))

The Sun itself scatters the Doppler velocity by several kilometers per
second from one pixel to the next,
so the shifts are easiest to see in what each method changed:
the difference between the Dopplergrams before and after it,
on a narrower color scale.

.. jupyter-execute::

    changes = {
        "removing the drift": dopplergrams["drift removed"] - dopplergrams["as observed"],
        "removing the trend": dopplergrams["trend removed too"] - dopplergrams["drift removed"],
        "removing the tilt": dopplergrams["tilt removed too"] - dopplergrams["trend removed too"],
    }

    plot(
        images=changes,
        position=obs.inputs.position,
        limit=3 * u.km / u.s,
        label="change in Doppler velocity (km/s)",
        nrows=1,
        ncols=3,
    )

The slit steps from east to west as time passes,
so the drift leaves a red band and a blue band across the raster for each
period of about two hours,
and the trend leaves a gradient from east to west.
The tilt leaves a gradient along the slit.

Where to use them
-----------------

Each method assumes that the Sun itself has no such shift,
once it is averaged over the rest of the raster,
which holds in the quiet Sun on the disk, as here, but not everywhere.

- :meth:`~soho.sumer.SpectrographObservation.remove_drift` needs exposures
  which span at least four hours, enough periods to tell a sinusoid from a
  curve, and returns the observation as it is otherwise.
- :meth:`~soho.sumer.SpectrographObservation.remove_trend` and
  :meth:`~soho.sumer.SpectrographObservation.remove_tilt` assume that the
  Sun has no gradient of the shift across the raster or along the slit.
  That holds in the quiet Sun, coronal holes, and filaments on the disk,
  apart from the gradient of the rotation of the Sun across a raster,
  which :meth:`~soho.sumer.SpectrographObservation.remove_trend` removes too.
  It does not hold in active regions, whose flows they would remove,
  nor near the limb, where the shift of a transition-region line changes
  with the distance from the center of the disk.

Their documentation gives the evidence that each shift is instrumental,
and how each is measured.
Where every pixel needs the same wavelengths,
as a band cut at fixed velocities or a model of the spectra does,
resample the spectra once, after all three, with
:meth:`~soho.sumer.SpectrographObservation.regrid_wavelength`,
as the Dopplergrams above do.
