"""How many processor threads a model may use, for reading several pages at the same time"""

import os

import onnxruntime as ort

VARIABLE = "HOMR_THREADS"


def session_options() -> ort.SessionOptions:
    """
    The default is all the threads that onnxruntime wants. With HOMR_THREADS set they are limited to
    that number, and wait without using the processor, which then is free for another page.
    """
    options = ort.SessionOptions()
    limit = os.environ.get(VARIABLE, "")
    if limit.isdigit() and int(limit) > 0:
        options.intra_op_num_threads = int(limit)
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return options
