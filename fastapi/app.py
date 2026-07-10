from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, model_validator
from enum import Enum
from predict import predict

# Define classes for categorical string values
class PropertyType(str, Enum):
    HOUSE = "House"
    APPARTMENT = "Appartment"

class PropertySubType(str, Enum):
    DUPLEX = "Duplex"
    FLAT = "Flat"
    FLAT_STUDIO = "FlatStudio"
    HOUSE = "House"
    MIXED_BUILDING = "MixedBuilding"
    GROUND_FLOOR = "GroundFloor"
    VILLA = "Villa"
    PENTHOUSE = "Penthouse"
    LOFT = "Loft"
    TRIPLEX = "Triplex"
    MASTER_HOUSE = "MasterHouse"
    BUNGALOW = "Bungalow"
    CHALET = "Chalet"
    COTTAGE = "Cottage"
    MANSION = "Mansion"

class PropertyCondition(str, Enum):
    EXCELLENT = "Excellent"
    FULLY_RENOVATED = "Fully renovated"
    TO_BE_RENOVATED = "To be renovated"
    NORMAL = "Normal"
    TO_RENOVATE = "To renovate"
    UNKNOWN = "Unknown"
    NEW = "New"
    TO_RESTORE = "To restore"
    UNDER_CONSTRUCTION = "Under construction"
    TO_DEMOLISH = "To demolish"

class Availability(str, Enum):
    ON_CONTRACT = "On contract"
    IMMEDIATELY = "Immediately"
    UNKNOWN = "Unknown"
    NEGOTIABLE = "Negotiable"
    SOON = "Soon"

class Province(str, Enum):
    BRUSSELS = "Brussels"
    LIEGE = "Liège"
    VLAAMS_BRABANT = "Vlaams brabant"
    NAMUR = "Namur"
    LUXEMBOURG = "Luxembourg"
    HAINAUT = "Hainaut"
    BRABANT_WALLON = "Brabant wallon"
    LIMBURG = "Limburg"
    OOST_VLAANDEREN = "Oost vlaanderen"
    WEST_VLAANDEREN = "West vlaanderen"
    ANTWERP = "Antwerp"

# Returns latitude and longitude of the head city of a province given as argument
def province_coordinates(province : str) -> list:
    match province:
        case "Brussels":
            return [50.8504, 4.34878]
        case "Liège":
            return [50.6337, 5.56749]
        case "Vlaams brabant":
            return [50.8796, 4.70093]
        case "Namur":
            return [50.4669, 4.86746]
        case "Luxembourg":
            return [49.6833, 5.81667]
        case "Hainaut":
            return [50.4541, 3.95229]
        case "Brabant wallon":
            return [50.7172, 4.60138]
        case "Limburg":
            return [50.9311, 5.33781]
        case "Oost vlaanderen":
            return [51.05, 3.71667]
        case "West vlaanderen":
            return [51.2089, 3.22424]
        case "Antwerp":
            return [51.2199, 4.40346]
        case _:
            return [50.85, 4.35]

# Define property class that will be sent to API as request body 
# and set type and default values to attributes
class PropertyIn(BaseModel):
    # required attributes
    property_type: PropertyType
    livable_surface: int
    province: Province
    # optional attributes
    latitude: float | None = None
    longitude: float | None = None
    property_subtype: PropertySubType = PropertySubType.HOUSE
    date_of_construction: int = 2026
    property_condition: PropertyCondition = PropertyCondition.UNKNOWN
    number_of_bedrooms: int = 3
    number_of_bathrooms: int = 1
    elevator: bool = False
    terrace: int = 0
    furnished: bool = False
    availability: Availability = Availability.SOON
    garage: int = 0
    land_surface: int = 150
    energy_consumption: int = 10000
    garden: int = 100
    balcony: bool = False
    swimming_pool: bool = False

    # Sets latitude of longitude based on province if it is equal to None
    @model_validator(mode = "after")
    def set_coords_from_province(self):
        if self.longitude is None or self.latitude is None:
            lat, lon = province_coordinates(self.province)
            if self.longitude is None:
                self.longitude = lon
            if self.latitude is None:
                self.latitude = lat
        return self

# Response model
class PredictOut(BaseModel):
    prediction: float = 0.
    status: int = 200

# Create FastAPI instance
app = FastAPI(title = "ImmoEliza Price API", 
              description = "Predict real-estate prices from property features.")

@app.get("/", summary = "Health check", 
         description = "Returns a simple status to confirm the API is running.")
async def alive() -> dict:
    '''
    Get operation on path "/"
    :return : a dict with "response" = "alive" if the server is running
    '''
    return {"response" : "alive", "status" : 200}

@app.post("/predict", summary = "Predict property price", description = (
          "Accepts a property payload and returns the predicted price.\n\n"
          "- Validates enum fields (type, subtype, condition, ...)\n"
          "- Uses default values for missing optional fields"),
          response_model = PredictOut)
async def predict_price(property : PropertyIn):
    '''
    Post operation on path "/predict"
    :input : a dict with data of a property in JSON format
    :return : a prediction in JSON format with the predicted price and the status
    '''
    try:
        property_dict = property.model_dump()
        prediction = predict(property_dict)
        if prediction["status"] == 200:
            return PredictOut(prediction=prediction["price"], status=200)
        else:
            return PredictOut(prediction=0, status=prediction["status"])
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Bad value: {str(e)}")
    except KeyError as e:
        raise HTTPException(status_code=500, detail=f"Missing key: {str(e)}")