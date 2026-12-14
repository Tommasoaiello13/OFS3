"""Truncation: is the top of the central building inside the frame (TRUNCATED, COMPLETE, OCCLUDED or NO_FACADE).

No code runs at import and no model is loaded: the module reads the outputs of module 2 (``segmentation``) and, when
given, of the separator (``separation``); ``pipeline`` or the view policy calls them first.
``python -m ofs3.truncation`` runs the offline self check."""
from .rule import (AXIS_HALF, BLD_TO_TOP, CLEAR, HIDDEN_BLD, HIDDEN_OTHER, HIDDEN_VEG, NEIGHBOUR, STACK_FRAMED, W_SKY,
                   COMPLETE, CUT, HIDDEN, NO_BUILDING, NO_FACADE, NO_VOTE, NOT_CLEAR, OCCLUDED,
                   SKY, TRUNCATED, VEGETATION, VISIBLE, WIDTH_STATES, TruncationVerdict, axis_top, blob_values,
                   column_top_state, verdict, whole_blob_truncated, width_column_state, width_top)
from .pitch_rule import TILE_NOT_AVAILABLE, PitchDecision, next_step

__all__ = ["verdict", "blob_values", "whole_blob_truncated", "axis_top", "column_top_state", "TruncationVerdict",
           "TRUNCATED", "COMPLETE", "OCCLUDED", "NO_FACADE", "CLEAR", "NOT_CLEAR", "NO_BUILDING", "VISIBLE", "HIDDEN",
           "CUT", "NO_VOTE", "SKY", "VEGETATION", "AXIS_HALF", "width_top", "width_column_state",
           "WIDTH_STATES", "W_SKY",
           "HIDDEN_VEG", "HIDDEN_BLD", "HIDDEN_OTHER", "BLD_TO_TOP", "STACK_FRAMED", "NEIGHBOUR",
           "next_step", "PitchDecision", "TILE_NOT_AVAILABLE"]
