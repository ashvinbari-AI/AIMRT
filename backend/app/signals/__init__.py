"""Feature groups added on top of features.build_features, one module per data source / signal family.

Every function takes the (date, ticker) feature frame and returns it with new columns. All inputs must be known
before the forecast session (pre-open) or by 09:20 IST (post-open); missing data becomes NaN, never an error.
"""
