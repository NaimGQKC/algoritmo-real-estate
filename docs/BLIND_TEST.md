# Prueba ciega con datos de agua (borrador, sin enviar)

Para el Ayuntamiento de Zaragoza / Ecociudad. Lo envía una persona, tras revisión de protección de datos.

> **Asunto:** Propuesta de prueba ciega: detección de viviendas vacías sin ceder datos personales
>
> Hemos desarrollado un método que señala viviendas probablemente vacías usando solo datos abiertos.
> Queremos medir si acierta, sin recibir ningún dato individual.
>
> Adjuntamos una lista de referencias catastrales en dos grupos, A y B, sin nombres. Pedimos únicamente
> estos totales **por grupo**, para los últimos 12 meses:
>
> 1. Viviendas localizadas en sus registros.
> 2. Viviendas con consumo cero.
> 3. Viviendas con consumo inferior a 6 m³ al año.
> 4. Viviendas sin contrato de agua en vigor.
>
> No pedimos consumos, titulares ni qué vivienda concreta está en cada caso. El cálculo se hace en sus sistemas.
> Si el resultado es bueno, el Ayuntamiento puede usar el método para su propia política de vivienda vacía.

**In plain English:** we give them two mixed groups of flats, ours and similar random ones, without saying which is
which. They send back eight numbers. Nobody's private data leaves their office.

**How to read the answer.** We expect about 15% almost no water in our group and about 5% in the other.
With 384 flats each, that gap is far too big to be luck (10% against 5% would still count; 8% would not be clear).
If both groups come out the same, our named flats do not work and we should stop offering them.
Very low water use is still not proof of an empty home: second homes look the same.

Files: `python make_blind_test.py` writes `blind_test.csv` (send this) and `blind_test_key.txt` (**do not send**).
