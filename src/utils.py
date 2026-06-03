import os
import pandas as pd
import numpy as np

# Factory Coordinates
FACTORY_LOCATIONS = {
    "Lot's O' Nuts": (32.881893, -111.768036),
    "Wicked Choccy's": (32.076176, -81.088371),
    "Sugar Shack": (48.11914, -96.18115),
    "Secret Factory": (41.446333, -90.565487),
    "The Other Factory": (35.1175, -89.971107)
}

# Product-Factory Mapping
PRODUCT_FACTORY_MAPPING = {
    "Wonka Bar - Nutty Crunch Surprise": "Lot's O' Nuts",
    "Wonka Bar - Fudge Mallows": "Lot's O' Nuts",
    "Wonka Bar -Scrumdiddlyumptious": "Lot's O' Nuts",
    "Wonka Bar - Milk Chocolate": "Wicked Choccy's",
    "Wonka Bar - Triple Dazzle Caramel": "Wicked Choccy's",
    "Laffy Taffy": "Sugar Shack",
    "SweeTARTS": "Sugar Shack",
    "Nerds": "Sugar Shack",
    "Fun Dip": "Sugar Shack",
    "Fizzy Lifting Drinks": "Sugar Shack",
    "Everlasting Gobstopper": "Secret Factory",
    "Hair Toffee": "The Other Factory",
    "Lickable Wallpaper": "Secret Factory",
    "Wonka Gum": "Secret Factory",
    "Kazookles": "The Other Factory"
}

# US State Centroids for distance calculation
STATE_COORDS = {
    'Alabama': (32.806671, -86.791130), 'AL': (32.806671, -86.791130),
    'Alaska': (61.370716, -152.404419), 'AK': (61.370716, -152.404419),
    'Arizona': (33.729759, -111.431221), 'AZ': (33.729759, -111.431221),
    'Arkansas': (34.969704, -92.373123), 'AR': (34.969704, -92.373123),
    'California': (36.116203, -119.681564), 'CA': (36.116203, -119.681564),
    'Colorado': (39.059811, -105.311104), 'CO': (39.059811, -105.311104),
    'Connecticut': (41.597782, -72.755371), 'CT': (41.597782, -72.755371),
    'Delaware': (39.318523, -75.507141), 'DE': (39.318523, -75.507141),
    'Florida': (27.766279, -81.686783), 'FL': (27.766279, -81.686783),
    'Georgia': (33.040619, -83.643074), 'GA': (33.040619, -83.643074),
    'Hawaii': (21.094318, -157.498337), 'HI': (21.094318, -157.498337),
    'Idaho': (44.240459, -114.478828), 'ID': (44.240459, -114.478828),
    'Illinois': (40.349457, -88.986137), 'IL': (40.349457, -88.986137),
    'Indiana': (39.849426, -86.258278), 'IN': (39.849426, -86.258278),
    'Iowa': (42.011539, -93.210526), 'IA': (42.011539, -93.210526),
    'Kansas': (38.526600, -96.726486), 'KS': (38.526600, -96.726486),
    'Kentucky': (37.668140, -84.670067), 'KY': (37.668140, -84.670067),
    'Louisiana': (31.169546, -91.867805), 'LA': (31.169546, -91.867805),
    'Maine': (44.693947, -69.381927), 'ME': (44.693947, -69.381927),
    'Maryland': (39.063946, -76.802101), 'MD': (39.063946, -76.802101),
    'Massachusetts': (42.230171, -71.530106), 'MA': (42.230171, -71.530106),
    'Michigan': (43.326618, -84.536062), 'MI': (43.326618, -84.536062),
    'Minnesota': (45.694454, -93.900192), 'MN': (45.694454, -93.900192),
    'Mississippi': (32.747309, -89.690326), 'MS': (32.747309, -89.690326),
    'Missouri': (38.456085, -92.288368), 'MO': (38.456085, -92.288368),
    'Montana': (46.921925, -110.454353), 'MT': (46.921925, -110.454353),
    'Nebraska': (41.125370, -98.268082), 'NE': (41.125370, -98.268082),
    'Nevada': (38.313515, -117.055374), 'NV': (38.313515, -117.055374),
    'New Hampshire': (43.452492, -71.563896), 'NH': (43.452492, -71.563896),
    'New Jersey': (40.298904, -74.521011), 'NJ': (40.298904, -74.521011),
    'New Mexico': (34.840515, -106.248482), 'NM': (34.840515, -106.248482),
    'New York': (42.165726, -74.948051), 'NY': (42.165726, -74.948051),
    'North Carolina': (35.630066, -79.806419), 'NC': (35.630066, -79.806419),
    'North Dakota': (47.528912, -99.784012), 'ND': (47.528912, -99.784012),
    'Ohio': (40.388783, -82.764915), 'OH': (40.388783, -82.764915),
    'Oklahoma': (35.565342, -96.928917), 'OK': (35.565342, -96.928917),
    'Oregon': (44.572021, -122.070938), 'OR': (44.572021, -122.070938),
    'Pennsylvania': (40.590752, -77.209755), 'PA': (40.590752, -77.209755),
    'Rhode Island': (41.680893, -71.511780), 'RI': (41.680893, -71.511780),
    'South Carolina': (33.856890, -80.945007), 'SC': (33.856890, -80.945007),
    'South Dakota': (44.299782, -99.438828), 'SD': (44.299782, -99.438828),
    'Tennessee': (35.747845, -86.692345), 'TN': (35.747845, -86.692345),
    'Texas': (31.054487, -97.563461), 'TX': (31.054487, -97.563461),
    'Utah': (40.150032, -111.862434), 'UT': (40.150032, -111.862434),
    'Vermont': (44.045876, -72.710686), 'VT': (44.045876, -72.710686),
    'Virginia': (37.769337, -78.169968), 'VA': (37.769337, -78.169968),
    'Washington': (47.400902, -121.490494), 'WA': (47.400902, -121.490494),
    'West Virginia': (38.491226, -80.954453), 'WV': (38.491226, -80.954453),
    'Wisconsin': (44.268543, -89.616508), 'WI': (44.268543, -89.616508),
    'Wyoming': (42.755966, -107.302490), 'WY': (42.755966, -107.302490)
}

def get_state_coords(state):
    """Return coordinates (lat, lon) for a US state, default to US center if not found."""
    return STATE_COORDS.get(state, (39.8283, -98.5795))

def load_data(filepath):
    """Load and parse date fields from logistics dataset."""
    df = pd.read_csv(filepath)
    df['Order Date'] = pd.to_datetime(df['Order Date'])
    df['Ship Date'] = pd.to_datetime(df['Ship Date'])
    return df
