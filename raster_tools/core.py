import warnings

import dask
import dask.array as da
import numpy as np
import odc.geo.xr as odcxr
import rioxarray as xrio
import xarray as xr


class NoSpatialDimensionsError(Exception): ...


class NoSpatialDimensionsWarning(Warning): ...


def _rio_has_spatial_dims(xobj):
    try:
        _ = xobj.rio.x_dim
        _ = xobj.rio.y_dim
        return True
    except xrio.exceptions.MissingSpatialDimensionError:
        return False


def _find_spatial_dims(obj):
    if _rio_has_spatial_dims(obj):
        return (obj.rio.y_dim, obj.rio.x_dim)
    dims = obj.dims
    if len(dims) < 2:
        return None
    sdims = odcxr.spatial_dims(obj, relaxed=True)
    if sdims is not None:
        return sdims
    dims = [
        dim
        for dim in dims
        if dim not in ("band", "bands", "time", "wavelength", "wavelengths")
    ]
    dim1 = dims[-2]
    dim2 = dims[-1]
    if (obj.coords[dim1].dtype.kind != "f") or (
        obj.coords[dim2].dtype.kind != "f"
    ):
        # odc.geo.xr.spatial_dims will throw out dims that are not floats. We
        # relax that here
        return (dim1, dim2)
    return None


def _get_extra_dims(dims, sdims):
    # Grab the extra dims in the order they appear in the data
    extra = tuple(set(dims) - set(sdims))
    return tuple(dims[dims.index(ed)] for ed in extra)


def get_mask_from_data(data, nv=None):
    if nv is None:
        if isinstance(data, (list, np.ndarray)):
            mod = np
        elif isinstance(data, da.Array):
            mod = da
        elif isinstance(data, xr.DataArray):
            mod = xr
        else:
            raise TypeError()
        mask = mod.zeros_like(data, dtype=bool)
        if (mod == da and mask.npartitions == 1) or (
            mod == xr and getattr(mask.data, "npartitions", 2) == 1
        ):
            # https://github.com/dask/dask/issues/11531
            mask |= False
    else:
        mask = np.isnan(data) if np.isnan(nv) else data == nv
    if isinstance(data, xr.DataArray):
        mask = mask.rio.write_nodata(None)
    return mask


@xr.register_dataarray_accessor("rts")
class XRasterArray:
    def __init__(self, xdata):
        self._xdata = xdata
        # NOTE: Can't set any state in the constructor that relies on the .rio
        # accessor. This is because the .rio accessor does not seem to provide
        # valid information when called within this constructor.

    def _check_sdims(self):
        if not self.has_sdims:
            raise NoSpatialDimensionsError(
                "Could not find spatial dimensions."
            )

    def _warn_if_no_sdims(self, msg=None):
        if not self.has_sdims:
            if msg is None:
                msg = (
                    "Could not find spatial dimenions. Operation may not work "
                    "as expected."
                )
            warnings.warn(msg, NoSpatialDimensionsWarning, stacklevel=2)

    @property
    def _rio(self):
        return self._xdata.rio

    # Spatial properties

    @property
    def has_sdims(self):
        return _rio_has_spatial_dims(self._xdata)

    @property
    def xdim(self):
        self._check_sdims()
        return self._rio.x_dim

    @property
    def ydim(self):
        self._check_sdims()
        return self._rio.y_dim

    @property
    def sdims(self):
        self._check_sdims()
        return self.ydim, self.xdim

    @property
    def x(self):
        self._check_sdims()
        return self._xdata[self.xdim].to_numpy()

    @property
    def y(self):
        self._check_sdims()
        return self._xdata[self.ydim].to_numpy()

    @property
    def crs(self):
        """The raster's coordinate reference system.

        This is a :obj:`rasterio.crs.CRS` object or `None`."""
        return self._rio.crs

    @property
    def geotransform(self):
        """The affine transformation for the raster data.

        This is an :obj:`affine.Affine` object.

        """
        # TODO: rename to transform?
        self._warn_if_no_sdims()
        return self._rio.transform(True)

    @property
    def affine(self):
        """The affine transformation for the raster data.

        This is an :obj:`affine.Affine` object.

        """
        # Duplicated to reflect original raster_tools API
        # TODO: legacy name
        return self.geotransform

    @property
    def resolution(self):
        """The x and y cell sizes as a tuple. Values can be negative."""
        # Just a convenience method to round out the API
        self._warn_if_no_sdims()
        return self._rio.resolution(True)

    @property
    def bounds(self):
        """Bounds tuple (minx, miny, maxx, maxy)"""
        self._check_sdims()
        return self._rio.bounds(True)

    @property
    def geobox(self):
        """The :obj:`odc.geo.geobox.GeoBox` for the raster data."""
        self._check_sdims()
        return self._xdata.odc.geobox

    # Data properties

    @property
    def nodata(self):
        return self._rio.nodata

    @property
    def null_value(self):
        # TODO: legacy name
        return self.nodata

    @property
    def is_masked(self):
        return self.nodata is not None

    @property
    def data(self):
        return self._xdata.data

    @property
    def mask(self):
        return get_mask_from_data(self._xdata.data, self.nodata)

    @property
    def xmask(self):
        return get_mask_from_data(self._xdata, self.nodata)

    # Dask data properties

    @property
    def is_dask_backed(self):
        return dask.is_dask_collection(self._xdata)

    @property
    def nchunks(self):
        if self.is_dask_backed:
            return self._xdata.data.npartitions
        return 0

    @property
    def chunk_grid_shape(self):
        if self.is_dask_backed:
            return self._xdata.data.numblocks
        return (1,) * self._xdata.ndim

    # Methods

    def set_crs(self, crs):
        return self._rio.write_crs(crs)

    def set_spatial_dims(self, ydim, xdim):
        # TODO: add inplace?
        return self._rio.set_spatial_dims(x_dim=xdim, y_dim=ydim)

    def find_spatial_dims(self):
        return _find_spatial_dims(self._xdata)

    def find_and_set_spatial_dims(self):
        result = self.find_spatial_dims()
        if result is not None:
            ydim, xdim = result
            return self.set_spatial_dims(ydim, xdim)
        raise NoSpatialDimensionsError("Could not find spatial dims.")

    def set_nodata(self, new_nodata, allow_promotion=False):
        if new_nodata is None:
            return self._rio.write_nodata(new_nodata)

    def astype(self, dtype):
        pass
