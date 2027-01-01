"""ndi.viz.fun - Find the documents of a stimulus with a certain purpose.

MATLAB equivalent: ``+ndi/+viz/+fun``
"""

from .purpose import (
    stimuluspurpose2stimulusresponse,
    stimuluspurpose2stimulusresponsequery,
    stimuluspurpose2tuning,
)

__all__ = [
    "stimuluspurpose2stimulusresponse",
    "stimuluspurpose2stimulusresponsequery",
    "stimuluspurpose2tuning",
]
