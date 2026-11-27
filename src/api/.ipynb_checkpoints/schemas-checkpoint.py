from pydantic import BaseModel

class SessionInput(BaseModel):
    Administrative: float
    Informational: float
    ProductRelated: float
    BounceRates: float
    ExitRates: float
    PageValues: float
    SpecialDay: float
    Month: str
    OperatingSystems: int
    Browser: int
    Region: int
    TrafficType: int
    VisitorType: str
    Weekend: bool
