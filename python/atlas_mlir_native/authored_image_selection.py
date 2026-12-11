"""Run authored image builders before committing their graph coverage."""

from dataclasses import replace
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory

from atlas_mlir.toolchain import bin_dir

from .soc import SOC
from .tile_abi import TileABI


class ImageSelection:
    def __init__(self, design, onchip):
        self.design = design
        self.onchip = onchip
        self.images = {}
        self.refused = set()
        self._geometry = None

    @property
    def geometry(self):
        if self._geometry is None:
            geometry = TileABI.selected(self.design, bin_dir())
            if self.onchip:
                geometry = replace(geometry, input_base=SOC.memory_region("atlas_data").base)
            self._geometry = geometry
        return self._geometry

    def allows(self, key, build, *args, **kwargs):
        if key in self.refused:
            return False
        try:
            with TemporaryDirectory(prefix="atlas-authored-proof-") as directory:
                # The phase builders reuse the same images across sites. Leave
                # successful variants reusable even when a later variant refuses.
                build(self.design, self.geometry, *args, Path(directory), self.images, "proof", **kwargs)
        except (ValueError, CalledProcessError):
            self.refused.add(key)
            return False
        return True


class SelectedTiles(dict):
    """Allocate publication image indices in execution order, reusing proved bytes."""

    def __init__(self, selection):
        super().__init__()
        self.selection = selection

    def restore(self, key):
        if key not in self and self.selection is not None:
            image = self.selection.images.get(key)
            if image is not None:
                self[key] = (len(self), *image[1:])
        return key in self
