# SPDX-License-Identifier: Apache-2.0
"""The tests run on the package and the recorded books of this repository: no engine, no database, no model."""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
