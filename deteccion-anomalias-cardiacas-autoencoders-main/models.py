from sqlalchemy import Column, Integer, Float, String, DateTime
from datetime import datetime
from database import Base

class ECGRegistro(Base):
    __tablename__ = "ecg_registros"

    id = Column(Integer, primary_key=True, index=True)
    error_reconstruccion = Column(Float)
    clasificacion = Column(String)
    fecha = Column(DateTime, default=datetime.utcnow)