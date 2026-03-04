# coding=utf-8

# -----------------------------
# IMPORTAR LIBRERÍAS
# -----------------------------
import pymysql
from fastapi import FastAPI

# -----------------------------
# CONEXIÓN A MARIADB (XAMPP)
# -----------------------------
DB_HOST = "localhost"
DB_NAME = "lumexbd"
DB_USER = "root"
DB_PASWD = ""  # está vacío

cc = pymysql.connect(
    host=DB_HOST,
    user=DB_USER,
    password=DB_PASWD,
    database=DB_NAME
)

cursor = cc.cursor(pymysql.cursors.DictCursor)

# -----------------------------
# CREAR APP FASTAPI
# -----------------------------
app = FastAPI()

@app.get("/")
def root():
    return {"message": "Lumex API funcionando correctamente 🚀"}

#TABLA 1:pacientes 
# coding=utf-8

# -----------------------------
# IMPORTAR LIBRERÍAS
# -----------------------------
import pymysql
from fastapi import FastAPI

# -----------------------------
# CONEXIÓN A MARIADB (XAMPP)
# -----------------------------
DB_HOST = "localhost"
DB_NAME = "lumexbd"
DB_USER = "root"
DB_PASWD = ""  # en XAMPP normalmente está vacío

cc = pymysql.connect(
    host=DB_HOST,
    user=DB_USER,
    password=DB_PASWD,
    database=DB_NAME
)

cursor = cc.cursor(pymysql.cursors.DictCursor)

# -----------------------------
# CREAR APP FASTAPI
# -----------------------------
app = FastAPI()

@app.get("/")
def root():
    return {"message": "Lumex API funcionando correctamente "}

#tabla 2: ecg_registros
@app.get("/ecg")
def get_ecg():
    cursor.execute("SELECT * FROM ecg_registros")
    return cursor.fetchall()

@app.post("/ecg")
def insert_ecg(paciente_id:int, categoria:int):
    sql="INSERT INTO ecg_registros (paciente_id,categoria) VALUES (%s,%s)"
    cursor.execute(sql,(paciente_id,categoria))
    cc.commit()
    return {"message":"ECG insertado"}

@app.put("/ecg/{id}")
def update_ecg(id:int,categoria:int):
    cursor.execute("UPDATE ecg_registros SET categoria=%s WHERE id=%s",(categoria,id))
    cc.commit()
    return {"message":"ECG actualizado"}

@app.delete("/ecg/{id}")
def delete_ecg(id:int):
    cursor.execute("DELETE FROM ecg_registros WHERE id=%s",(id,))
    cc.commit()
    return {"message":"ECG eliminado"}

#TABLA 3: modelos
@app.get("/modelos")
def get_modelos():
    cursor.execute("SELECT * FROM modelos")
    return cursor.fetchall()

@app.post("/modelos")
def insert_modelo(nombre_modelo:str,version:str):
    sql="INSERT INTO modelos (nombre_modelo,version) VALUES (%s,%s)"
    cursor.execute(sql,(nombre_modelo,version))
    cc.commit()
    return {"message":"Modelo insertado"}

@app.put("/modelos/{id}")
def update_modelo(id:int,version:str):
    cursor.execute("UPDATE modelos SET version=%s WHERE id=%s",(version,id))
    cc.commit()
    return {"message":"Modelo actualizado"}

@app.delete("/modelos/{id}")
def delete_modelo(id:int):
    cursor.execute("DELETE FROM modelos WHERE id=%s",(id,))
    cc.commit()
    return {"message":"Modelo eliminado"}

#TABLA 4: metricas
@app.get("/metricas")
def get_metricas():
    cursor.execute("SELECT * FROM metricas")
    return cursor.fetchall()

@app.post("/metricas")
def insert_metrica(modelo_id:int,especificidad:float,sensibilidad:float,umbral:float):
    sql="INSERT INTO metricas (modelo_id,especificidad,sensibilidad,umbral) VALUES (%s,%s,%s,%s)"
    cursor.execute(sql,(modelo_id,especificidad,sensibilidad,umbral))
    cc.commit()
    return {"message":"Métrica insertada"}

@app.put("/metricas/{id}")
def update_metrica(id:int,umbral:float):
    cursor.execute("UPDATE metricas SET umbral=%s WHERE id=%s",(umbral,id))
    cc.commit()
    return {"message":"Métrica actualizada"}

@app.delete("/metricas/{id}")
def delete_metrica(id:int):
    cursor.execute("DELETE FROM metricas WHERE id=%s",(id,))
    cc.commit()
    return {"message":"Métrica eliminada"}

#TABLA 5:predicciones 
@app.get("/predicciones")
def get_predicciones():
    cursor.execute("SELECT * FROM predicciones")
    return cursor.fetchall()

@app.post("/predicciones")
def insert_prediccion(ecg_id:int,resultado:bool,perdida:float):
    sql="INSERT INTO predicciones (ecg_id,resultado,perdida) VALUES (%s,%s,%s)"
    cursor.execute(sql,(ecg_id,resultado,perdida))
    cc.commit()
    return {"message":"Predicción insertada"}

@app.put("/predicciones/{id}")
def update_prediccion(id:int,resultado:bool):
    cursor.execute("UPDATE predicciones SET resultado=%s WHERE id=%s",(resultado,id))
    cc.commit()
    return {"message":"Predicción actualizada"}

@app.delete("/predicciones/{id}")
def delete_prediccion(id:int):
    cursor.execute("DELETE FROM predicciones WHERE id=%s",(id,))
    cc.commit()
    return {"message":"Predicción eliminada"}

#TABLA 6: entrenamiento_historial
@app.get("/historial")
def get_historial():
    cursor.execute("SELECT * FROM entrenamiento_historial")
    return cursor.fetchall()

@app.post("/historial")
def insert_historial(modelo_id:int,epoch:int,loss:float,val_loss:float):
    sql="INSERT INTO entrenamiento_historial (modelo_id,epoch,loss,val_loss) VALUES (%s,%s,%s,%s)"
    cursor.execute(sql,(modelo_id,epoch,loss,val_loss))
    cc.commit()
    return {"message":"Historial insertado"}

@app.put("/historial/{id}")
def update_historial(id:int,loss:float):
    cursor.execute("UPDATE entrenamiento_historial SET loss=%s WHERE id=%s",(loss,id))
    cc.commit()
    return {"message":"Historial actualizado"}

@app.delete("/historial/{id}")
def delete_historial(id:int):
    cursor.execute("DELETE FROM entrenamiento_historial WHERE id=%s",(id,))
    cc.commit()
    return {"message":"Historial eliminado"}

