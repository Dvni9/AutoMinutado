# Explicacion



### 1. El "GPS" de las personas (YOLO Tracking)
Antes, si una persona se cruzaba con otra, el programa se liaba. Ahora he activado el `model.track` de YOLO. 
- Le pone un "ID" único a cada persona que aparece. 
- Aunque la persona se gire de espaldas o se tape un segundo, el ID se mantiene. Ya no dependemos solo de verle la cara en cada puto frame.

### 2. Memoria de Identidad (Propagación)
Esto es lo más clave. Antes intentábamos reconocer la cara en cada frame. Ahora:
1. Seguimos al ID #1.
2. En cuanto pillamos un frame donde se le ve la cara bien, decimos
3. Automáticamente, todos los frames de ese ID #1 se marcan como Paco, aunque esté de espaldas.
4. Minutados mucho más largos y continuos, sin huecos raros.

### 3. Optimizacion
He quitado lo de buscar caras en toda la imagen. Ahora el flujo es:
- YOLO busca personas .
- Si encuentra una persona, recortamos solo su zona y ahí buscamos la cara.
- Así la IA no pierde el tiempo buscando caras en el jarrón del fondo o en un cuadro.

### 4. Sistema de Votos 
Para no liarla, el programa "vota". Si en un track de 50 frames, 40 dicen que es "Dani" y 10 dicen que es "un desconocido", gana Dani por goleada. Esto quita los falsos positivos que daban antes un poco de por culo.

### 5. Reconocimiento por la pinta
He metido un modelo nuevo (MobileNetV3) que reconoce a la gente por su silueta y forma. 
- Ya no hace falta verle la cara para saber quién es.
- Si sale de espaldas o de lado, el programa compara su "forma" con las fotos le das. Ayuda un huevo cuando no hay cara.

### 6. El truco de la ropa 
Esto es nuevo. Ahora el programa se fija en los colores que llevas.
- Separa el cuerpo en torso y piernas (camiseta y pantalones).
- Si vas de azul y negro, se guarda ese perfil de colores. 
- Lo mejor: en cuanto la IA te pilla la cara un segundo, "aprende" automáticamente qué ropa llevas en ese vídeo concreto para no perderte ni de coña aunque te pongas a bailar de espaldas.

### 7. Sensor de cortes de cámara
He añadido un detector de cortes para que el Excel no sea un caos.
- El programa huele cuando cambia el plano (edición).
- Si la cámara corta a otro sitio y luego vuelve, ahora sabe que son dos apariciones distintas y no te las pega en una sola de 10 minutos si ha habido peña por medio.
- Eso sí, si la cámara solo gira o hace zoom y tú segues ahí, el tramo no se cierra. No es tonto.

### 8. Votación  
Ahora el programa no se la juega a una carta, es la idea que plantee para lo de captación. 
1. Cara (vale x5 puntos).
2. Cuerpo/Silueta (vale x2 puntos).
3. Colores de la ropa (vale x1 punto).
Si las tres cosas dicen que eres tú, te marca en el Excel. Si hay dudas o los votos no cuadran, pasa de largo para no meter basura de falsos positivos.


