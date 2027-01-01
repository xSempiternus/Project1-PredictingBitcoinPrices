# Project1-PredictingBitcoinPrices
Este proyecto tiene como objetivo desarrollar un modelo predictivo utilizando técnicas de Machine Learning. En este caso específico se utilizó el Bagging para estimar el precio del Bitcoin a partir de datos históricos en funcion del precio y los días.

> **Backtest verificado (dic 2026).** Con una alineación sin mirar el futuro, costos de 0,1 % por operación y comparación contra el mercado, el modelo gana +25,6 % en 214 días, pero **comprar y mantener gana +83,9 %** y una prueba de permutación no distingue sus señales del azar (p = 0,74). Detalle en [Backtest: ¿le gana al mercado?](#backtest-le-gana-al-mercado). **Fuera de muestra** (jul 2023 a dic 2026, días que el modelo nunca vio) pierde -12,4 %, mientras comprar y mantener gana +53,6 %; ver [la tabla](#fuera-de-muestra-datos-hasta-hoy-y-señal-de-mañana).

# Requisitos (revisar el archivo requirements.txt)

Python 3.x
Bibliotecas de Machine Learning, como scikit-learn, numpy y pandas.

# Instalación

Clona o descarga este repositorio en tu máquina local.

Abre una terminal y navega hasta el directorio del proyecto.

Crea y activa un entorno virtual (opcional, pero se recomienda).

Ejecuta el siguiente comando para instalar las dependencias:

pip install -r requirements.txt

# Uso

Asegúrate de tener los datos históricos del precio del Bitcoin en un archivo CSV. Puedes obtener estos datos de la siguiente manera:
Ve a "https://finance.yahoo.com/quote/BTC-USD/history/".
Descarga los datos históricos en formato CSV.
Coloca el archivo CSV con los datos en la carpeta "data" del proyecto o en la carpeta donde estes ejecutando el codigo.

Ejecuta el notebook "data_preprocessing.ipynb" ubicado en la carpeta "notebooks". Este notebook se encargará de realizar el preprocesamiento de los datos, como la limpieza, transformación y normalización. Es de suma importancia saber el directorio del archivo CSV, de esta forma se podrá implementar lo que sigue.

(Opcional)
Puedes revisar el notebook "exploratory_analisis" para visualizar una profundización de los datos utilizados para el modelo. 
    
Una vez finalizado el preprocesamiento, ejecuta el notebook "Bagging_modeling.ipynb" ubicado en la carpeta "notebooks". Este notebook contiene la implementación del modelo de regresión y la evaluación del rendimiento del modelo.


# Descripción del Código

Este código implementa un modelo de bagging para predecir el precio del Bitcoin. A continuación se describe el flujo de trabajo del código:

Importación de bibliotecas: Se importan las bibliotecas necesarias, como NumPy, Pandas, y scikit-learn (sklearn), así como el módulo simulate del archivo simulator.py.

Configuración de la semilla aleatoria: Se establece la semilla aleatoria utilizando np.random.seed() para garantizar la reproducibilidad de los resultados.

Inicialización del modelo: Se crea un objeto BaggingRegressor con n_estimators=42 y base_estimator=DecisionTreeRegressor(max_depth=1). Esto significa que se utilizarán 20 estimadores base, que en este caso son árboles de decisión con una profundidad máxima de 1.Puedes ir variando estos valores para ver como va cambiando el modelo en si.

Carga de datos: Se lee un archivo CSV llamado 'BTC-USD.csv' utilizando Pandas. Los datos se almacenan en un DataFrame llamado data. A continuación, se imprime la forma de los datos para verificar que se hayan cargado correctamente.

Preprocesamiento de datos: Se eliminan las filas que contienen valores faltantes utilizando data.dropna(). Luego, la columna 'Date' se convierte en un objeto de fecha y se establece como índice utilizando pd.to_datetime() y set_index() respectivamente. A continuación, se calculan las diferencias porcentuales entre los valores de cierre consecutivos y se almacenan en un array llamado diffs.

Creación de datos de entrada: Se define una función llamada create_x_data() que crea los datos de entrada x_data para el modelo. Estos datos se generan utilizando las diferencias calculadas anteriormente y se desplazan en el tiempo para crear características de retraso. En este caso, se crea un total de 20 características de retraso utilizando un bucle for. Los datos de entrada se escalan multiplicándolos por 100.

Reproductibilidad: Se redondean los datos de entrada y salida a 8 decimales para garantizar la reproducibilidad de los resultados.

Validación de retroceso caminando hacia adelante: Se establece una ventana de tamaño 150 y se realiza la validación de retroceso caminando hacia adelante. En cada iteración, se selecciona una ventana de datos de entrada y salida correspondientes y se ajusta el modelo utilizando lr.fit(). A continuación, se realiza una predicción para el siguiente punto de datos fuera de la ventana y se almacena en un array llamado preds.

Evaluación del rendimiento: Se calcula el error cuadrático medio (MSE) entre las predicciones y los valores reales utilizando metrics.mean_squared_error(). Se imprime el valor del MSE en porcentaje.

Gráfico final: Se llama a la función simulate() del módulo simulator para generar un gráfico que muestra la simulación del rendimiento del modelo. Éste será de precio v/s tiempo.
    
Finalmente se guarda el modelo con la extensión .pkl


# Backtest: ¿le gana al mercado?

`src/backtest.py` repite el walk-forward del notebook (mismo modelo: 28 árboles de profundidad 2, 20 rezagos, ventana de 150 días, umbral de ±0,5 %) y lo mide contra dos referencias en los mismos días: **comprar y mantener** y un **modelo ingenuo** que predice que mañana el retorno será igual al de hoy.

```
pip install numpy pandas scikit-learn matplotlib pytest
python src/backtest.py --hasta 2023-07-03 --grafico reports/backtest.png
python -m pytest tests
```

Período evaluado: 2022-12-02 a 2023-07-03 (214 días), costo 0,1 % por operación.

| Estrategia | Retorno total | Sharpe anual | IC 95 % del Sharpe | Caída máxima | Operaciones | Días comprado | Permutación p |
|---|---:|---:|---|---:|---:|---:|---:|
| Modelo (Bagging) | +25,6 % | 1,24 | -1,60 a 3,87 | -17,6 % | 8 | 53 % | 0,74 |
| Modelo (Bagging), sin costos | +26,7 % | 1,27 | -1,55 a 3,91 | -17,6 % | 8 | 53 % | – |
| Ingenuo: mañana = hoy | +40,4 % | 1,71 | -1,55 a 4,60 | -24,0 % | 85 | 55 % | 0,37 |
| Comprar y mantener | +83,9 % | 2,48 | -0,35 a 5,11 | -18,7 % | 1 | 100 % | – |

Error del pronóstico (retorno en %): MAE 1,72, RMSE 2,41; acierta la dirección el 48 % de los días.

![Curvas de valor del backtest](reports/backtest.png)

**Cómo se mide.** Sharpe anualizado con 365 días (el mercado no cierra). El intervalo de confianza sale de 5.000 remuestreos por bloques de 10 días, que conservan la autocorrelación de corto plazo. La prueba de permutación reordena al azar las mismas predicciones 2.000 veces: un valor p alto significa que el modelo no elige *cuándo* estar comprado mejor que el azar con la misma cantidad de señales.

**Qué cambió respecto del notebook.**
- **Fuga del futuro.** El notebook predecía con la fila `i+151` y el simulador compraba al cierre `i+150`, así que el primer rezago que veía el modelo era el retorno de la propia operación (correlación 0,999 con el retorno operado; lo comprueba `test_el_notebook_veia_el_retorno_de_la_operacion`). Con las mismas métricas y costos, esa versión daba Sharpe 1,57 y +38 %; corregida, 1,24 y +25,6 %.
- **El Sharpe de 1,18 no es comparable.** El notebook lo calcula por operación cerrada, sin anualizar ni costos, y en este período cierra sólo 4 operaciones. `src/simulator.py` reproduce exactamente esa cifra (y el MSE 5,69 y MAE 1,72) con `trade_log` y `sharpe_por_operacion`.

**Conclusión.** En este período alcista el modelo no le gana a quedarse comprado, ni siquiera al ingenuo, y el intervalo del Sharpe es tan ancho que con 214 días no se puede afirmar que su rendimiento ajustado por riesgo sea positivo. Para decir algo más firme hacen falta más años de datos y otros regímenes de mercado (bajista y lateral).

## Fuera de muestra: datos hasta hoy y señal de mañana

El modelo y su umbral se eligieron con los datos de arriba, que terminan el 2023-07-03. Para medirlo en días que nunca vio:

```
python src/actualizar.py                         # baja los cierres de BTC hasta ayer y muestra la señal de mañana
python src/backtest.py --desde 2023-07-04        # mismo backtest, sólo desde jul 2023
```

`actualizar.py` baja las velas diarias de Yahoo Finance (días UTC; la de hoy todavía no cierra), agrega al CSV sólo los días que faltan sin tocar los que ya estaban y no guarda nada si falta algún día. `--desde` sigue entrenando con los 150 días previos a cada día evaluado; sólo cambia qué días entran en la tabla. Sin `--hasta`, `backtest.py` también imprime la señal para el día siguiente al último cierre con la misma regla: compra si el retorno predicho supera +0,5 %, sale si baja de -0,5 % y, si queda entre medio, mantiene la última señal.

Período evaluado: 2023-07-04 a 2026-12-29 (1.275 días), costo 0,1 % por operación. Datos al 2026-12-29.

| Estrategia | Retorno total | Sharpe anual | IC 95 % del Sharpe | Caída máxima | Operaciones | Días comprado | Permutación p |
|---|---:|---:|---|---:|---:|---:|---:|
| Modelo (Bagging) | -12,4 % | 0,07 | -0,94 a 1,11 | -61,4 % | 66 | 64 % | 0,75 |
| Modelo (Bagging), sin costos | -6,4 % | 0,12 | -0,89 a 1,17 | -59,6 % | 66 | 64 % | – |
| Ingenuo: mañana = hoy | -25,3 % | -0,11 | -1,30 a 1,06 | -56,9 % | 500 | 50 % | 0,57 |
| Comprar y mantener | +53,6 % | 0,50 | -0,50 a 1,55 | -65,5 % | 1 | 100 % | – |

Error del pronóstico (retorno en %): MAE 1,77, RMSE 2,56; acierta la dirección el 50 % de los días.

![Curvas de valor fuera de muestra](reports/backtest_fuera_de_muestra.png)

**Conclusión fuera de muestra.** En tres años y medio con subidas y caídas fuertes, el modelo termina perdiendo dinero, acierta la dirección lo mismo que una moneda (50 %) y la prueba de permutación vuelve a no distinguirlo del azar (p = 0,75). Estar fuera el 36 % de los días no lo protegió: su caída máxima (-61 %) es casi la del mercado (-66 %). Con estas variables (sólo retornos pasados) el modelo no tiene poder predictivo; usar su señal para operar no está justificado.

# App: repartir un aporte mensual

https://xsempiternus.github.io/Project1-PredictingBitcoinPrices/ (se instala en el celular desde el menú del navegador). También por terminal: `python src/aporte.py 100000`.

Los porcentajes son fijos (`ETAPAS` en `src/aporte.py`); el modelo sólo decide si la parte de Bitcoin se compra o va al destino estable. `.github/workflows/app.yml` recalcula la señal varias veces al día y publica `web/`. El monto se guarda sólo en el dispositivo. No es asesoría financiera.

# Análisis y conclusiones


Notamos que el precio irá variando en funcion del tiempo y va a subir a su punto máximo en el rango entre 100 y 150. A partir de estos resultados se genera la variación de ganancias(gráfico profit). Por lo que el periodo de mayor ganancia se encuentra justamente en el rango anteriormente mencionado.

El modelo con max_depth= 2 tiene un MSE ligeramente menor (5.69) en comparación con el modelo con max_depth= 3 (5.75). En términos de precisión de la predicción, un MSE más bajo indica un mejor ajuste del modelo a los datos de entrenamiento.

En cuanto a la variable Sharpe , el modelo con max_depth=2 tiene un índice de Sharpe más alto (1.18) en comparación con el modelo con max_depth=3 (0.49). Un índice de Sharpe más alto indica un mejor rendimiento ajustado al riesgo de la inversión o estrategia

Al comparar los resultados del modelo con max_depth=2 y max_depth=3, podemos observar que el modelo con max_depth=3 tiene un MAE ligeramente más alto (1.75) en comparación con el modelo con max_depth=2 (1.72). Esto indica que, en promedio, el modelo con max_depth=3 tiene un error de aproximadamente 1.75 unidades, mientras que el modelo con max_depth=2 tiene un error de aproximadamente 1.72 unidades. Por lo tanto, en términos de la magnitud promedio de los errores, el modelo con max_depth=2 parece tener un rendimiento ligeramente mejor.

En cuanto al RMSE el modelo con max_depth=3 también tiene un valor ligeramente más alto (2.40) en comparación con el modelo con max_depth=2 (2.39). Esto indica que, en promedio, el modelo con max_depth=3 tiene una diferencia de aproximadamente 2.40 unidades entre las predicciones y los valores reales, mientras que el modelo con max_depth=2 tiene una diferencia de aproximadamente 2.39 unidades. Similar al MAE, esto sugiere que el modelo con max_depth=2 tiene un rendimiento ligeramente mejor en términos de la magnitud promedio de los errores.
A partir del análisis de estas variables es recomendable usar el modelo con max_depth=2, ya que es un modelo ligeramente mejor. Sin embargo, los resultados son bastante cercanos por lo que será decision de cada uno el utilizar un modelo u otro.

Un análisis más detallado esta en la carpeta "reports".


# Contribución

Las contribuciones a este proyecto son bienvenidas. Si encuentras algún problema o tienes alguna sugerencia, por favor, crea un "issue" en este repositorio.

# Contacto

Si tienes alguna pregunta o consulta relacionada con este proyecto, puedes contactarme a través de mi dirección de correo electrónico nikoantu@gmail.com.

