
from pydantic import BaseModel


class SessionInput(BaseModel):

    # Numerical features
    Administrative: float
    Administrative_Duration: float

    Informational: float
    Informational_Duration: float

    ProductRelated: float
    ProductRelated_Duration: float

    BounceRates: float
    ExitRates: float
    PageValues: float
    SpecialDay: float

    # Categorical features
    Month: str
    OperatingSystems: int
    Browser: int
    Region: int
    TrafficType: int
    VisitorType: str
    Weekend: bool
