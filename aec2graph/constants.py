"""Classes of the annotations (doc/label-studio-config.xml) and of the model.

Label ids are 1-based: 0 is reserved for the "no object" / "no edge" class of the model. The node classes
actually used by a dataset (all the labels or a grouping, see ``aec2graph.classes``) are stored in the
``meta`` of every split, so the rest of the code never assumes a fixed list.
"""

ROOM_LABELS = ['Bedroom', 'Garage', 'Kitchen', 'Outdoor', 'Room', 'Storage', 'Bathroom', 'LivingRoom', 'HallWay',
               'DiningRoom', 'OpenToBelow']
ITEM_LABELS = ['Doors', 'OpenSpace', 'Chair', 'Toilet', 'Sink', 'Shower', 'Table', 'Couch', 'Stove', 'Car', 'Stairs',
               'TableWithChairs', 'Window', 'Washer', 'WaterHeater', 'Dryer', 'Dishwasher', 'Refrigerator', 'Freezer',
               'Oven', 'Microwave', 'Bathtub', 'Bidet', 'Bed', 'Nightstand', 'Dresser', 'Wardrobe', 'Cabinet', 'Desk',
               'Bookshelf', 'Television', 'Armchair', 'Bench', 'Fireplace', 'AirConditioner', 'Radiator', 'Boiler',
               'ElectricalPanel', 'Elevator', 'Closet', 'LaundryBasket', 'Plant', 'Lamp', 'Rug', 'UnknownItem']
NODE_LABELS = ROOM_LABELS + ITEM_LABELS
EDGE_CLASSES = ['connected_to', 'contains']
