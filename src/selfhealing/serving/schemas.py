"""Pydantic contracts for the prediction API."""

from pydantic import BaseModel, ConfigDict, Field

from selfhealing.data.contracts import FEATURES, RANGES


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    season: int = Field(..., ge=RANGES["season"][0], le=RANGES["season"][1])
    yr: int = Field(..., ge=RANGES["yr"][0], le=RANGES["yr"][1])
    mnth: int = Field(..., ge=RANGES["mnth"][0], le=RANGES["mnth"][1])
    hr: int = Field(..., ge=RANGES["hr"][0], le=RANGES["hr"][1])
    holiday: int = Field(..., ge=RANGES["holiday"][0], le=RANGES["holiday"][1])
    weekday: int = Field(..., ge=RANGES["weekday"][0], le=RANGES["weekday"][1])
    workingday: int = Field(..., ge=RANGES["workingday"][0], le=RANGES["workingday"][1])
    weathersit: int = Field(..., ge=RANGES["weathersit"][0], le=RANGES["weathersit"][1])
    temp: float = Field(..., ge=RANGES["temp"][0], le=RANGES["temp"][1])
    atemp: float = Field(..., ge=RANGES["atemp"][0], le=RANGES["atemp"][1])
    hum: float = Field(..., ge=RANGES["hum"][0], le=RANGES["hum"][1])
    windspeed: float = Field(..., ge=RANGES["windspeed"][0], le=RANGES["windspeed"][1])

    def to_feature_dict(self) -> dict[str, int | float]:
        data = self.model_dump()
        return {name: data[name] for name in FEATURES}


class PredictResponse(BaseModel):
    prediction: float
    model_name: str
    model_version: str
    model_alias: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str


class ReadyResponse(BaseModel):
    status: str
    model_name: str
    model_alias: str
    model_version: str | None = None


class ReloadResponse(BaseModel):
    status: str
    model_name: str
    model_alias: str
    model_version: str
