# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""Time-dependent sources for electromagnetic simulations."""

from ..tfsf import TFSFSource
from .beam import Beam
from .current import (
    ContinuousSource,
    CurrentSource,
    CustomSource,
    GaussianSource,
    MagneticCurrentSource,
)
from .dipole import Dipole
from .gaussian_packet import GaussianPacket
from .mode_packet import ModePacket
from .plane_wave import PlaneWave
from .pulse import Pulse
from .source import Source, WaveformSource
from .wave_packet import AngledWavePacket, WavePacket

__all__ = [
    "AngledWavePacket",
    "Beam",
    "ContinuousSource",
    "CurrentSource",
    "CustomSource",
    "Dipole",
    "GaussianPacket",
    "GaussianSource",
    "MagneticCurrentSource",
    "ModePacket",
    "PlaneWave",
    "Pulse",
    "Source",
    "TFSFSource",
    "WaveformSource",
    "WavePacket",
]
