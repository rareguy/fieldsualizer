from .base import Sketch
from .cell import Cell
from .circle import Circle
from .fractal import Fractal
from .fujii import Fujii, FujiiAnimated
from .field import Field
from .flow import Flow
from .fujii3d import Fujii3D
from .galaxies import Galaxies
from .hexgrid import Hexgrid
from .perlin import Perlin
from .walker import Walker
from .watercolor import Watercolor

SKETCHES = {cls.name: cls for cls in (Fujii, FujiiAnimated, Galaxies, Circle, Fractal, Perlin,
                                 Cell, Fujii3D, Hexgrid, Walker, Watercolor, Field, Flow)}

__all__ = ["Sketch", "SKETCHES", "Fujii", "FujiiAnimated", "Galaxies", "Circle", "Fractal",
           "Perlin",
           "Cell", "Fujii3D", "Hexgrid", "Walker", "Watercolor", "Field", "Flow"]
