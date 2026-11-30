"""Check whether endpoints that serve the same model answer alike.

``verify-provider run`` sends the same matrix rows to a reference endpoint
and one or more candidates, under one pinned sampling configuration.
``verify-provider report`` pairs the answers row by row and reports, per
candidate, a Newcombe interval for the pass-rate difference and a TOST
verdict against a margin chosen before the run.
"""
