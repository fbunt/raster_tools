import numpy as np
import pytest
import rioxarray as xrio
import xarray as xr

from raster_tools import core as rts_core


def xa_raster_():
    return xrio.open_rasterio(
        "tests/data/raster/dem_small.tif", chunks=(1, "auto", "auto")
    )


@pytest.fixture
def xa_raster():
    return xa_raster_()


def get_n_dim_names(n):
    return tuple(f"dim{i}" for i in range(n))


def xa_no_sdims_(n_extra_dims):
    extra_dims = get_n_dim_names(n_extra_dims)
    sdims = ("first", "second")
    ny, nx = 4, 3
    return xr.DataArray(
        np.zeros((2,) * n_extra_dims + (ny, nx)),
        coords=(
            *[np.arange(2) for i in range(n_extra_dims)],
            np.arange(ny)[::-1],
            np.arange(nx),
        ),
        dims=extra_dims + sdims,
    )


@pytest.fixture
def n_extra_dims():
    return 0


@pytest.fixture
def xa_no_sdims(n_extra_dims):
    return xa_no_sdims_(n_extra_dims)


@pytest.fixture
def xa_nodata():
    return -1


@pytest.fixture
def xa_dtype():
    return None


@pytest.fixture
def xa_masked(n_extra_dims, xa_nodata, xa_dtype):
    # dtype = "int" if xa_dtype is None else xa_dtype
    # data
    pass


def test_rts_accessor(xa_raster):
    assert isinstance(xa_raster.rts, rts_core.XRasterArray)


def test_rts_sdims(xa_raster):
    xa = xa_raster
    assert xa.rts.has_sdims
    assert xa.rts.sdims == ("y", "x")
    assert xa.rts.ydim == "y"
    assert xa.rts.xdim == "x"
    assert xa.rts.xdim == xa.rio.x_dim
    assert xa.rts.ydim == xa.rio.y_dim


def test_rts_x_and_y(xa_raster):
    xa = xa_raster
    assert isinstance(xa.rts.x, np.ndarray)
    assert isinstance(xa.rts.y, np.ndarray)
    assert np.allclose(xa.rts.x, xa["x"].to_numpy())
    assert np.allclose(xa.rts.y, xa["y"].to_numpy())


@pytest.mark.parametrize("xa", [xa_raster_(), xa_no_sdims_(0)])
def test_rts_crs(xa):
    if xa.rio.crs is None:
        assert xa.rts.crs is None
    else:
        assert xa.rts.crs == xa.rio.crs
        assert xa.rts.crs != 3857
        xa = xa.rio.write_crs(3857)
        # Make sure that we show the update
        assert xa.rts.crs == xa.rio.crs


@pytest.mark.parametrize("n_extra_dims", [0, 1, 2])
def test_rts_find_sdims(xa_no_sdims):
    assert not xa_no_sdims.rts.has_sdims
    assert xa_no_sdims.rts.find_spatial_dims() == ("first", "second")


@pytest.mark.parametrize("n_extra_dims", [0, 1, 2])
def test_rts_set_spatial_dims(xa_no_sdims):
    assert not xa_no_sdims.rts.has_sdims
    xa = xa_no_sdims.rts.set_spatial_dims("first", "second")
    assert xa.rts.has_sdims
    assert xa.rts.ydim == "first"
    assert xa.rts.xdim == "second"
    # Make sure rioxarray picked up the change
    assert xa.rio.y_dim == "first"
    assert xa.rio.x_dim == "second"


# @pytest.mark.parametrize("n_extra_dims", [0, 1, 2])
def test_rts_find_and_set_spatial_dims(xa_no_sdims):
    assert not xa_no_sdims.rts.has_sdims
    xa = xa_no_sdims.rts.find_and_set_spatial_dims()
    # assert xa.rts.has_sdims
    assert xa.rts.ydim == "first"
    assert xa.rts.xdim == "second"
    # Make sure rioxarray picked up the change
    assert xa.rio.y_dim == "first"
    assert xa.rio.x_dim == "second"
