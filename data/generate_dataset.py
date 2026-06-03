import os
import random
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys

# Add parent directory to sys.path so we can import src.utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.utils import PRODUCT_FACTORY_MAPPING, FACTORY_LOCATIONS, STATE_COORDS

# Output file path
OUTPUT_DIR = os.path.dirname(__file__)
OUTPUT_PATH = os.path.join(OUTPUT_DIR, 'nassau_candy_logistics.csv')

# Seed for reproducibility
np.random.seed(42)
random.seed(42)

# State to Region mapping
STATE_TO_REGION = {
    'California': 'West', 'Oregon': 'West', 'Washington': 'West', 'Arizona': 'West', 'Nevada': 'West', 'Utah': 'West', 'Idaho': 'West', 'Montana': 'West', 'Wyoming': 'West', 'Colorado': 'West', 'New Mexico': 'West',
    'Texas': 'South', 'Louisiana': 'South', 'Arkansas': 'South', 'Oklahoma': 'South', 'Mississippi': 'South', 'Alabama': 'South', 'Tennessee': 'South', 'Kentucky': 'South', 'Georgia': 'South', 'Florida': 'South', 'South Carolina': 'South', 'North Carolina': 'South', 'Virginia': 'South', 'West Virginia': 'South', 'Maryland': 'South', 'Delaware': 'South',
    'New York': 'East', 'Pennsylvania': 'East', 'New Jersey': 'East', 'Connecticut': 'East', 'Rhode Island': 'East', 'Massachusetts': 'East', 'Vermont': 'East', 'New Hampshire': 'East', 'Maine': 'East',
    'Illinois': 'Central', 'Indiana': 'Central', 'Michigan': 'Central', 'Ohio': 'Central', 'Wisconsin': 'Central', 'Minnesota': 'Central', 'Iowa': 'Central', 'Missouri': 'Central', 'North Dakota': 'Central', 'South Dakota': 'Central', 'Nebraska': 'Central', 'Kansas': 'Central'
}

# State capital cities and representative zip codes
STATE_CITIES = {
    'California': ('Sacramento', '95814'), 'Oregon': ('Salem', '97301'), 'Washington': ('Olympia', '98501'),
    'Arizona': ('Phoenix', '85001'), 'Nevada': ('Carson City', '89701'), 'Utah': ('Salt Lake City', '84101'),
    'Idaho': ('Boise', '83701'), 'Montana': ('Helena', '59601'), 'Wyoming': ('Cheyenne', '82001'),
    'Colorado': ('Denver', '80201'), 'New Mexico': ('Santa Fe', '87501'), 'Texas': ('Austin', '78701'),
    'Louisiana': ('Baton Rouge', '70801'), 'Arkansas': ('Little Rock', '72201'), 'Oklahoma': ('Oklahoma City', '73101'),
    'Mississippi': ('Jackson', '39201'), 'Alabama': ('Montgomery', '36101'), 'Tennessee': ('Nashville', '37201'),
    'Kentucky': ('Frankfort', '40601'), 'Georgia': ('Atlanta', '30301'), 'Florida': ('Tallahassee', '32301'),
    'South Carolina': ('Columbia', '29201'), 'North Carolina': ('Raleigh', '27601'), 'Virginia': ('Richmond', '23219'),
    'West Virginia': ('Charleston', '25301'), 'Maryland': ('Annapolis', '21401'), 'Delaware': ('Dover', '19901'),
    'New York': ('Albany', '12201'), 'Pennsylvania': ('Harrisburg', '17101'), 'New Jersey': ('Trenton', '08601'),
    'Connecticut': ('Hartford', '06101'), 'Rhode Island': ('Providence', '02901'), 'Massachusetts': ('Boston', '02101'),
    'Vermont': ('Montpelier', '05602'), 'New Hampshire': ('Concord', '03301'), 'Maine': ('Augusta', '04330'),
    'Illinois': ('Springfield', '62701'), 'Indiana': ('Indianapolis', '46201'), 'Michigan': ('Lansing', '48901'),
    'Ohio': ('Columbus', '43215'), 'Wisconsin': ('Madison', '53701'), 'Minnesota': ('St. Paul', '55101'),
    'Iowa': ('Des Moines', '50301'), 'Missouri': ('Jefferson City', '65101'), 'North Dakota': ('Bismarck', '58501'),
    'South Dakota': ('Pierre', '57501'), 'Nebraska': ('Lincoln', '68501'), 'Kansas': ('Topeka', '66601')
}

# Division mapping for products
PRODUCT_DIVISIONS = {
    "Wonka Bar - Nutty Crunch Surprise": "Chocolate",
    "Wonka Bar - Fudge Mallows": "Chocolate",
    "Wonka Bar -Scrumdiddlyumptious": "Chocolate",
    "Wonka Bar - Milk Chocolate": "Chocolate",
    "Wonka Bar - Triple Dazzle Caramel": "Chocolate",
    "Laffy Taffy": "Gummy & Chewy",
    "SweeTARTS": "Sour Candy",
    "Nerds": "Novelties",
    "Fun Dip": "Novelties",
    "Fizzy Lifting Drinks": "Beverages",
    "Everlasting Gobstopper": "Hard Candy",
    "Hair Toffee": "Confections",
    "Lickable Wallpaper": "Novelties",
    "Wonka Gum": "Chewing Gum",
    "Kazookles": "Confections"
}

# Base pricing profile for products (B2B prices per unit)
PRODUCT_PRICES = {
    "Wonka Bar - Nutty Crunch Surprise": 3.50,
    "Wonka Bar - Fudge Mallows": 3.75,
    "Wonka Bar -Scrumdiddlyumptious": 4.25,
    "Wonka Bar - Milk Chocolate": 3.00,
    "Wonka Bar - Triple Dazzle Caramel": 3.90,
    "Laffy Taffy": 1.50,
    "SweeTARTS": 1.25,
    "Nerds": 1.80,
    "Fun Dip": 1.60,
    "Fizzy Lifting Drinks": 2.50,
    "Everlasting Gobstopper": 2.20,
    "Hair Toffee": 2.80,
    "Lickable Wallpaper": 5.00,
    "Wonka Gum": 1.10,
    "Kazookles": 2.40
}

# Base manufacturing margin percentage for products
PRODUCT_MARGINS = {
    "Wonka Bar - Nutty Crunch Surprise": 0.45,
    "Wonka Bar - Fudge Mallows": 0.44,
    "Wonka Bar -Scrumdiddlyumptious": 0.48,
    "Wonka Bar - Milk Chocolate": 0.40,
    "Wonka Bar - Triple Dazzle Caramel": 0.42,
    "Laffy Taffy": 0.55,
    "SweeTARTS": 0.52,
    "Nerds": 0.50,
    "Fun Dip": 0.48,
    "Fizzy Lifting Drinks": 0.35,
    "Everlasting Gobstopper": 0.50,
    "Hair Toffee": 0.42,
    "Lickable Wallpaper": 0.60,
    "Wonka Gum": 0.58,
    "Kazookles": 0.46
}

# Geodesic helper function (approximated for generation)
def calculate_approx_distance(lat1, lon1, lat2, lon2):
    # Rough distance calculation in miles
    R = 3958.8  # Earth radius in miles
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    return R * c

def generate_data(num_rows=10195):
    print(f"Generating {num_rows} rows of logistics data...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    start_date = datetime(2024, 1, 1)
    end_date = datetime(2026, 5, 1)
    date_delta = (end_date - start_date).days
    
    data = []
    
    ship_modes = ['Standard Class', 'Second Class', 'First Class', 'Same Day']
    ship_mode_weights = [0.55, 0.25, 0.15, 0.05]
    
    states = list(STATE_TO_REGION.keys())
    # Assign higher probability to states with larger populations (more orders)
    state_weights = [
        0.12 if s == 'California' else
        0.08 if s in ['Texas', 'New York', 'Florida'] else
        0.04 if s in ['Illinois', 'Pennsylvania', 'Ohio', 'Georgia', 'North Carolina', 'Michigan'] else
        0.015 for s in states
    ]
    # Normalize weights
    state_weights = [w / sum(state_weights) for w in state_weights]

    products = list(PRODUCT_FACTORY_MAPPING.keys())
    
    for i in range(1, num_rows + 1):
        row_id = i
        order_id = f"NC-{random.randint(2024, 2026)}-{100000 + i}"
        
        # Order Date
        days_offset = random.randint(0, date_delta)
        order_date = start_date + timedelta(days=days_offset)
        
        # Ship Mode
        ship_mode = random.choices(ship_modes, weights=ship_mode_weights)[0]
        
        # Customer Location
        state = random.choices(states, weights=state_weights)[0]
        region = STATE_TO_REGION[state]
        city, zip_code = STATE_CITIES[state]
        customer_id = f"CUST-{state[:3].upper()}-{random.randint(1000, 9999)}"
        
        # Product details
        product = random.choice(products)
        product_id = f"PRD-{product[:3].upper()}-{100 + list(PRODUCT_FACTORY_MAPPING.keys()).index(product)}"
        division = PRODUCT_DIVISIONS[product]
        
        # Order volume
        units = int(np.random.negative_binomial(10, 0.2) + 5)  # realistic right-skewed units distribution (B2B scale)
        
        # Pricing
        unit_price = PRODUCT_PRICES[product]
        # Introduce small bulk discounts for larger units
        if units > 50:
            unit_price *= 0.95
        elif units > 20:
            unit_price *= 0.98
            
        sales = round(units * unit_price, 2)
        
        # Factory Details
        factory = PRODUCT_FACTORY_MAPPING[product]
        
        # Calculate shipping delay parameters
        # Distances and delivery speed logic
        fac_lat, fac_lon = FACTORY_LOCATIONS[factory]
        cust_lat, cust_lon = STATE_COORDS[state]
        dist = calculate_approx_distance(fac_lat, fac_lon, cust_lat, cust_lon)
        
        # Delay simulation
        base_delay = {
            'Same Day': 0,
            'First Class': 1,
            'Second Class': 3,
            'Standard Class': 5
        }[ship_mode]
        
        # Distance penalty: add 1 day for every 600 miles
        distance_delay = int(dist / 600)
        
        # Random variance
        variance = random.choices([-1, 0, 1, 2], weights=[0.2, 0.5, 0.2, 0.1])[0]
        
        delay_days = max(0, base_delay + distance_delay + variance)
        
        # Same day must be same day (unless it's an outlier)
        if ship_mode == 'Same Day' and random.random() > 0.05:
            delay_days = 0
            
        # Outliers (bottlenecks) - 4% chance of significant delay
        is_outlier = random.random() < 0.04
        if is_outlier:
            delay_days += random.randint(4, 10)
            
        ship_date = order_date + timedelta(days=delay_days)
        
        # Profit Calculation
        # Profit depends on base margin, but is reduced by shipping distance (shipping cost penalty)
        base_margin = PRODUCT_MARGINS[product]
        
        # Shipping expense penalty: say $0.05 per unit per 500 miles, higher for express shipping
        shipping_rate = {
            'Same Day': 0.15,
            'First Class': 0.10,
            'Second Class': 0.06,
            'Standard Class': 0.03
        }[ship_mode]
        
        shipping_cost = (dist / 500.0) * shipping_rate * units
        
        # Base profit before shipping cost
        production_cost = sales * (1.0 - base_margin)
        gross_profit = round(sales - production_cost - shipping_cost, 2)
        
        # Make sure gross profit is not completely unrealistic
        if gross_profit < -0.1 * sales:
            gross_profit = round(-0.1 * sales, 2)
            
        cost = round(sales - gross_profit, 2)
        
        data.append({
            'Row ID': row_id,
            'Order ID': order_id,
            'Order Date': order_date.strftime('%Y-%m-%d'),
            'Ship Date': ship_date.strftime('%Y-%m-%d'),
            'Ship Mode': ship_mode,
            'Customer ID': customer_id,
            'Country/Region': 'United States',
            'City': city,
            'State/Province': state,
            'Postal Code': zip_code,
            'Division': division,
            'Region': region,
            'Product ID': product_id,
            'Product Name': product,
            'Sales': sales,
            'Units': units,
            'Gross Profit': gross_profit,
            'Cost': cost
        })
        
    df = pd.DataFrame(data)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Dataset successfully created and saved to {OUTPUT_PATH}!")
    return df

if __name__ == '__main__':
    generate_data()
