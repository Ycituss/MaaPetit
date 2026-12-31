"""L2 combinations: detections within one observation and closed-loop actions.

``Observation`` is re-exported as the opaque handle L3 passes back to L2 detections.
"""

from obsyc.agent.layers.l1 import Observation

__all__ = ["Observation"]
