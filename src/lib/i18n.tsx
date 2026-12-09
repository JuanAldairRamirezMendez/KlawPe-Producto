import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from 'react'

export type Locale = 'es' | 'qu' | 'ay'
export type ThemePreference = 'system' | 'light' | 'dark'
type Values = Record<string, string | number>

const catalogs: Record<Locale, Record<string, string>> = {
  es: {
    'compare.summary': '{name} está {altitude}. Su temperatura mínima es {tempDifference} °C respecto de la obra A y tiene {favorableHours} horas favorables de diferencia en la jornada.',
    'control.reading': 'Con la mezcla a {mix} °C, la franja {window} registra {min} °C como mínima, evaporación estimada de {evap} kg/m²/h y viento de hasta {wind} km/h. El día va de {low} a {high} °C; la humedad cae hasta {humidity} % y el viento pico llega a {peak} km/h a las {hour}.',
    'control.noWindow': 'El horario de trabajo configurado ya terminó para hoy. Revise el pronóstico de mañana.',
    'control.quickQuestion': '¿Vacío {when} o lo muevo?',
    'quick.window': 'Durante 3 h: mínima {min} °C, evaporación máx. {evap} kg/m²/h, viento máx. {wind} km/h.',
    'agenda.pourUntil': 'Vaciado hasta {hour}',
    'agenda.wind': 'Viento de {speed} km/h a las 15:00: proteger la superficie',
  },
  qu: {
    'Centro de control': 'Kamachiy qhaway', Planificador: 'Pacha akllaq', Checklist: 'Yuyay qillqa',
    'Comparar obras': 'Llamk’aykunata tupachiy', 'Registrar obra': 'Llamk’ayta qillqay',
    'Sistema de diseño': 'Rikchaypa kamachiy', 'Obra activa': 'Kichasqa llamk’ay',
    'Cambiar idioma': 'Simita tikray', Apariencia: 'Rikchay', Automático: 'Kikinmanta',
    'Tema claro': 'K’anchay rikchay', 'Tema oscuro': 'Tutayaq rikchay',
    'Bienvenido a Vaciado Andino': 'Vaciado Andino-man allin hamusqayki',
    'Pronóstico local para planificar el vaciado con información de tu zona.': 'Llaqtaykimanta willakuywanmi vaciadota wakichinki.',
    'Elige cómo quieres leer la aplicación. Puedes cambiarlo cuando quieras.': 'Akllay imayna ñawirinaykita. Munaspaqa maypipas tikray.',
    'Idioma de lectura': 'Ñawirinapaq simi', 'Puedes cambiarlo cuando quieras.': 'Munaspaykiqa maypipas tikray.',
    'Desde la costa hasta los Andes y la Amazonía': 'Qucha patamanta Andes hinallataq Amazonía-kama',
    'Los nombres de lugares y las unidades se mantienen como fueron registrados.': 'Llugarkunapa sutinkuna yupaykunapas qillqasqa hina kanku.',
    'Día del pronóstico': 'Pacha willakuypa p’unchaynin', Lectura: 'Ñawinchay',
    'Condiciones favorables': 'Allin pacha', 'Requiere medidas de protección': 'Amachayta wakichiy',
    'Conviene mover la fecha u hora': 'P’unchayta utaq horata tikray',
    'No quedan franjas de trabajo para este día.': 'Kay p’unchayqa manam llamk’ay pacha puchuqchu.',
    'La mañana ofrece la mejor oportunidad.': 'Tutamantaqa aswan allinmi.', 'La tarde ofrece la mejor oportunidad.': 'Ch’isinmi aswan allin.',
    'Hay franjas utilizables con medidas de protección.': 'Amachaywan llamk’ay pachakuna kan.',
    'Condiciones de riesgo detectadas.': 'Manchaypaq pachakuna tarisqa.', 'Sin franja': 'Mana pacha',
    'Ventana horaria recomendada': 'Akllasqa hora pacha', 'Mejor franja disponible': 'Aswan allin pacha',
    'Ventana recomendada': 'Akllasqa pacha', 'Hora local, UTC−5': 'Kay llaqta hora, UTC−5',
    Temperatura: 'Ruphariy', Viento: 'Wayra', Altitud: 'Hanaq kay', Humedad: 'Q’umir kay', 'Punto de obra': 'Llamk’ay t’ika',
    'Lectura del día': 'Kunan p’unchay ñawinchay', 'Ver checklist completo': 'Tukuy yuyay qillqata qhaway',
    'Ver checklist': 'Yuyay qillqata qhaway', 'Revisar pronóstico': 'Pacha willakuyta qhaway',
    'Consulta rápida': 'Utqay tapuy', '¿Vacío mañana a las 07:00 o lo muevo?': 'Paqarin 07:00-pichu vaciayman, icha tikraymanchu?',
    Día: 'P’unchay', 'Hora de inicio': 'Qallariy hora', 'Agenda del día': 'P’unchaypa ruraynin',
    Preparación: 'Wakichiy', 'Ventana favorable': 'Allin pacha', Reevaluar: 'Kutichiy qhaway',
    'Protección y curado': 'Amachay, ch’uyanchay', 'Condiciones estables': 'Allinlla pacha', Estable: 'Allinlla',
    Atención: 'Paqt’ay', Riesgo: 'Manchay', 'EN VIVO': 'KUNAN', 'MODELO AIRE': 'AIRE MODELUM',
    CACHÉ: 'WAQAYCHASQA', RESPALDO: 'YANAPAY', DEMOSTRACIÓN: 'RIKUCHIY', Actualizar: 'Musuqyachiy',
    'Actualizando…': 'Musuqyachichkan…', 'Exportar resumen': 'Pisi willayta hurquy', 'Fuente:': 'Maymanta:',
    Emitido: 'Paqarichisqa', 'Vigente hasta': 'Kaykama allin',
    'Sin conexión con el servicio meteorológico. Se muestran valores de demostración que no corresponden a la obra. No los use para decidir un vaciado.': 'Manam pacha willakuyman tinkisqachu. Rikuchiy yupaykunallam kachkan; ama vaciado akllanapaq hap’iychu.',
    'Consultando pronóstico para la ubicación de la obra…': 'Llamk’aypa maypi kasqanpaq pacha willakuyta maskachkan…',
    'Los valores meteorológicos son referenciales. La decisión final requiere pronóstico local actualizado, ficha técnica del concreto y supervisión profesional.': 'Pacha yupaykuna yanapanallapaqmi. Qhipa akllaypaq musuq pacha willakuy, concreto yachay qillqa, yachaq qhaway munan.',
    'La ingresa el usuario; el modelo no la predice. Afecta solo la evaporación estimada.': 'Qammi churanki; modelom manam willanchu. Yaku chinkay yupasqallatam tikran.',
    'Umbrales configurables': 'Tikray atina sayaykuna', 'Riesgo de frío': 'Chiriypa manchaynin',
    'Evaporación est.': 'Yaku chinkay yupasqa', 'GFS vs Downscaling 3 km': 'GFS icha 3 km-man uraychasqa',
    'Línea de tiempo horaria': 'Sapa hora pacha', 'Ranking de franjas de 3 horas': 'Kimsa hora pachakuna allinchasqa',
    'No hay franjas dentro de la jornada restante.': 'Puchuq llamk’ay pachapiqa manam pacha kanchu.',
    'Evaporación en kg/m²/h. Se guardan en este dispositivo.': 'Yaku chinkay kg/m²/h-pi. Kay dispositivopim waqaychasqa.',
    'Downscaling localizado en su obra': 'Llamk’aykipi uraychasqa', 'Nombre de la obra': 'Llamk’aypa sutin',
    Localidad: 'Llaqta', Latitud: 'Latitud', Longitud: 'Longitud', 'Altitud (m s.n.m.)': 'Hanaq kay (m s.n.m.)',
    'Tipo de elemento': 'Ima ruray', 'Temperatura estimada de mezcla': 'Chaqrusqa ruphariy', 'Notas adicionales': 'Aswan willakuy',
    'Ubicación en mapa': 'Maypi kasqan siqipi', 'Usar GPS': 'GPS-ta llamk’achiy', 'Obtener altitud': 'Hanaq kayta tariy',
    Amplitud: 'Chawpi rakiy', Pico: 'Aswan', DESACTUALIZADO: 'Mana musuq',
    'Ingrese el nombre de la obra.': 'Llamk’aypa sutinta churay.', 'Latitud entre −90 y 90.': 'Latitud −90 chaymanta 90-kama.',
    'Longitud entre −180 y 180.': 'Longitud −180 chaymanta 180-kama.', 'Altitud entre 0 y 6 800 m.': 'Hanaq kay 0 chaymanta 6 800 m-kama.',
    'Entre −5 y 45 °C.': '−5 chaymanta 45 °C-kama.', 'Intermedio': 'Chawpi',
    'Rango del día': 'P’unchaypa rakiy', 'Mínima 15:00': 'Uchuy 15:00-pi',
    Primario: 'Ñawpaq', Secundario: 'Iskay kaq', Ghost: 'Ghost',
    Paleta: 'Llimp’ikuna', 'Badge de estado': 'Kaykaynin qillqa', Botones: 'Ñit’inakuna',
    'Franja horaria': 'Hora pacha', 'Input de temperatura': 'Ruphariy churana', 'Tooltip técnico': 'Yachay willay',
    'Tarjeta de métrica': 'Tupuy qillqa', 'Pantalla 01 · versión móvil 390 px': 'Pantalla 01 · celular 390 px',
    'Tendencia estable': 'Mana tikraq rikchay', 'Temperatura horaria: GFS frente a modelo local': 'Sapa hora ruphariy: GFS chaymanta kay modelo',
    'T aire (°C)': 'Wayrapa T (°C)', 'HR (%)': 'Q’umir kay (%)', 'Evap. (kg/m²/h)': 'Yaku chinkay (kg/m²/h)',
    'Evaporación con la ecuación de Uno [pendiente de verificación frente a norma técnica]. Lluvia, radiación solar y nubosidad no están incluidas. La mejor franja se busca dentro de la jornada.': 'Uno yupaywan yaku chinkay [norma yachaywan takyachiy suyasqa]. Para, inti k’anchay, phuyu mana kachkanchu. Aswan allin pacha llamk’ay ukhupim maskasqa.',
    Editar: 'Tikray', 'Guardar obra': 'Llamk’ayta waqaychay', Cancelar: 'Saqiy', Eliminar: 'Chinkachiy', Cerrar: 'Wisq’ay',
    'Checklist de vaciado': 'Vaciadopa yuyay qillqan', 'Antes del vaciado': 'Vaciado manaraq',
    'Durante el vaciado': 'Vaciado kashaqtin', 'Después del vaciado': 'Vaciado tukuspa', Avance: 'Ñawpaq puriy',
    'Confirmar pronóstico local vigente': 'Kunan pacha willakuyta takyachiy',
    'Revisar la ficha técnica del concreto': 'Concreto-pa yachay qillqanta qhaway',
    'Tiempo de fraguado, aditivos y rango de temperatura de colocación.': 'Takyay pacha, yapasqa hampikuna, churay ruphariy sayay.',
    'Confirmar mixer, cuadrilla y hora de llegada': 'Mixer-ta, llamk’aqkunata, chayamuy horata takyachiy',
    'Registrar temperatura del aire y del concreto cada hora': 'Sapa hora wayrapa, concretopa ruphariyninta qillqay',
    'Iniciar curado según el plan de calidad': 'Allin kay wakichiy hina ch’uyanchayta qallariy',
    'Anotar condiciones en el cuaderno de obra': 'Pachakunata llamk’ay qillqapi qillqay',
    'Preparar medios de protección térmica previstos en el plan de calidad': 'Allin kay wakichiy ukhupi ruphay amachaykunata wakichiy',
    'Verificar que agregados, agua y base no presenten hielo': 'Yapay rumi, yaku, tiqsi rit’i mana kachkanchu qhaway',
    'Evaluar barreras cortaviento y humedecer la base antes de colocar': 'Wayra amachayta qhaway, churay manaraq tiqsimanta yakuyachiy',
    'Tener a disposición el método de curado inmediato (membrana, láminas o aspersión)': 'Utqay ch’uyanchayta wakichiy (qara, q’aytu utaq yakuchay)',
    'Observar viento en la superficie de la losa': 'Losapa hawanpi wayrata qhaway',
    'El viento del modelo es a 10 m, no a nivel de la losa.': 'Modelopa wayran 10 m-pim tupusqa, manam losapa hawanpichu.',
    'Use “Exportar resumen” para adjuntar fuente, hora de emisión y vigencia.': '“Pisi willayta hurquy” ñit’iy maymanta, hora, allin kaykama qillqanapaq.',
    'Las medidas de protección las define el ingeniero responsable según las normas aplicables [verificar norma técnica peruana de concreto en clima frío y cálido]. Esta lista informa condiciones; no ordena acciones.': 'Amachaykunata ingeniero kamachiqmi kamachin. Kay qillqa pachakunatam willan; ruraykunataqa manam kamachinchu.',
    'Apoyo a la planificación; no sustituye la decisión del ingeniero responsable.': 'Wakichiyta yanapan; ingeniero kamachiqpa akllayninta manam rantinchu.',
    'No incluye lluvia, radiación ni nubosidad.': 'Para, inti k’anchay, phuyu mana kachkanchu.',
    'Comparar ubicaciones': 'Lugarkunata tupachiy', 'Comparar el mismo proyecto en dos ubicaciones': 'Huk wakichiyta iskay llaqtapi tupachiy',
    'Registrar una segunda ubicación a distinta altitud para comparar frío, evaporación y mejor franja.': 'Chaymanta iskay kaq llaqtata huk hanaq kaypi qillqay; chiriypi, chinkaypi, aswan allin pachapi tupachinapaq.',
    'Obra A · activa': 'Llamk’ay A · kichasqa', 'Obra B · comparar con': 'Llamk’ay B · tupachiy',
    'Mejor franja': 'Aswan allin pacha', 'Lectura comparada': 'Tupachisqa ñawinchay',
    'Temperatura mínima': 'Uchuy ruphariy', 'Horas favorables': 'Allin hora pachakuna', 'Evap. máx.': 'Yaku chinkay aswan',
    'Resumen para el cuaderno de obra': 'Llamk’ay qillqapa pisi willaynin', 'Descargar PDF': 'PDF-ta uraykachiy',
    'Copiar texto': 'Qillqasqata kopiay', Copiado: 'Kopiasqa',
    'Saltar al contenido': 'Allinman pasay',
    FAVORABLE: 'ALLIN', INTERMEDIO: 'CHAWPI', REVISAR: 'QHAWAY',
    'Registro de obra': 'Llamk’ayta qillqay', 'Editar obra': 'Llamk’ayta tikray',
    'Los datos del sitio determinan el pronóstico localizado y el cálculo de riesgos.': 'Llamk’aypa willakuyninmi pacha willakuyta, manchay yupayta wakichin.',
    'Ingrese coordenadas válidas': 'Allin coordenadakunata churay',
    'Altitud del terreno completada. Verifíquela con el plano de la obra.': 'Hanaq kay hunt’asqa. Llamk’ay siq’ipi takyachiy.',
    'No se pudo consultar la altitud. Ingrésela manualmente.': 'Manam hanaq kayta tariyta atirqanchu. Makillawan churay.',
    'GPS no disponible en este dispositivo.': 'Kay dispositivopi GPS manam kanchu.',
    'Buscando señal GPS…': 'GPS señalta maskachkan…',
    'Coordenadas y altitud completadas por GPS.': 'GPS-manta coordenadakuna, hanaq kaypas hunt’asqa.',
    'No se pudo obtener la ubicación. Ingrese los datos manualmente.': 'Manam maypi kasqanta tariyta atirqanchu. Willaykunata makillawan churay.',
    '¿Eliminar esta obra?': '¿Kay llamk’ayta chinkachiyta munankichu?',
    'Alternativa': 'Huk akllay', 'ref. a 10 m': '10 m-pi tupusqa', 'viento referencial a 10 m': 'wayra 10 m-pi tupusqa',
    'MEJOR FRANJA': 'ASWAN ALLIN PACHA', AHORA: 'KUNAN',
    'h de jornada': 'h llamk’aymanta',
    'Los valores de viento se muestran como referencia.': 'Wayra yupaykuna yanapanallapaq rikuchisqa.',
    'Tendencia up': 'Wichariq rikchay', 'Tendencia down': 'Uraykuq rikchay', 'Tendencia flat': 'Kikillan rikchay',
    'No se pudo sincronizar las obras con el backend; se conservaron en este navegador.': 'Backend-pi llamk’aykunata tupachiyta mana atirqanchu; kay navegadorpi waqaychasqa.',
    'No se pudo guardar la obra en el backend; el cambio quedó solo en este navegador.': 'Backend-pi llamk’ayta waqaychayta mana atirqanchu; tikrayqa kay navegadorllapim kachkan.',
    'No se pudo eliminar la obra del backend; no se quitó de la lista.': 'Backend-manta llamk’ayta chinkachiyta mana atirqanchu; listamanta manam hurqusqa.',
    'No se pudo sincronizar la configuración de la obra.': 'Llamk’aypa wakichisqanta tupachiyta mana atirqanchu.',
    'No se pudo generar el PDF desde el backend. El resumen sigue disponible para imprimir desde el navegador.': 'Manam PDF-ta rurayta atirqanchu. Pisi willayta navegadorpi ñit’iyta atinki.',
    'compare.summary': '{name} {altitude}. Temperatura míninim {tempDifference} °C, obra A-wan tupaspa; {favorableHours} allin hora pacha aswan utaq pisi kan.',
    'más arriba': 'aswan hanay', 'más abajo': 'aswan uray', 'a la misma altitud': 'kikillan hanay',
    'control.reading': 'Chaqrusqa {mix} °C kaptin, {window} pachapi uchuy ruphariy {min} °C, yaku chinkay {evap} kg/m²/h, wayra {wind} km/h. P’unchayqa {low}–{high} °C; q’umir kay {humidity} %-kama uraykun, wayra aswan {peak} km/h {hour}-pi.',
    'control.noWindow': 'Kunan p’unchaypaq wakichisqa llamk’ay hora tukusqa. Paqarin pacha willakuyta qhaway.',
    'control.quickQuestion': '{when}-ta vaciaymanchu, icha tikraymanchu?',
    'quick.window': 'Kimsa horapi: uchuy {min} °C, yaku chinkay aswan {evap} kg/m²/h, wayra aswan {wind} km/h.',
    'agenda.pourUntil': '{hour}-kama vaciado',
    'agenda.wind': '15:00-pi {speed} km/h wayra: hawan amachay.',
    'Temperatura y evaporación dentro de los umbrales configurados.': 'Ruphariy, yaku chinkaypas kamachisqa sayay ukhupim kachkan.',
    'Al menos un indicador está en nivel intermedio.': 'Huk tupuyqa chawpi sayaypim kachkan.',
    'Al menos un indicador supera el umbral de revisión.': 'Huk tupuyqa qhaway sayayta yallisqan.',
    'Encofrado, acero, mezcla y cuadrilla': 'Encofrado, acero, chaqruy, llamk’aqkuna',
    'Contrastar con pronóstico actualizado': 'Musuq pacha willakuywan tupachiy',
    'Mantener curado húmedo': 'Ch’uyanchayta unu unu waqaychay',
    'Sin agenda: no quedan franjas de trabajo hoy.': 'Kunanqa manam llamk’ay pacha puchuqchu.',
    'Los ítems con etiqueta se agregan según las condiciones previstas.': 'Unanchasqa ruraykunaqa pacha hina yapasqa kanku.',
    'Avance del checklist': 'Yuyay qillqapa ñawpaq puriynin',
    'POR RIESGO DE FRÍO': 'CHIRIY MANCHAYRAYKU',
    'POR EVAPORACIÓN': 'YAKU CHINKAYRAYKU',
    'Mínima en la franja {min} °C; umbral de revisión {threshold} °C.': 'Pachapi uchuy {min} °C; qhaway sayay {threshold} °C.',
    'Mínima nocturna prevista {min} °C.': 'Tuta uchuy ruphariy {min} °C.',
    'Evaporación máx. del día {evap} kg/m²/h; viento pico {wind} km/h.': 'P’unchay yaku chinkay aswan {evap} kg/m²/h; wayra aswan {wind} km/h.',
    'Sugerido a las {time}.': '{time}-pi rurayta yuyachin.',
    'Emitido {time}; contrastar si tiene más de {hours} h.': '{time}-pi paqarisqa; {hours} horamanta aswan machu kaptin tupachiy.',
    'Franja sugerida {start} — {end}.': 'Yuyachisqa pacha {start} — {end}.',
    'Medir la temperatura de la mezcla y compararla con la ingresada ({mix} °C)': 'Chaqrusqapa ruphariyninta tupuy, churakusqawan tupachiy ({mix} °C)',
    'Revisar encofrado, acero y limpieza del elemento ({element})': 'Encofrado, acero, ruraypa pichasqanta qhaway ({element})',
  },
  ay: {
    'Centro de control': 'Uñjaña taypi', Planificador: 'Wakicht’iri', Checklist: 'Amtawi qillqa',
    'Comparar obras': 'Irnaqäwinaka kikipt’ayaña', 'Registrar obra': 'Irnaqäwi qillqanta', 'Sistema de diseño': 'Luräwi kamachi',
    'Obra activa': 'Jichha irnaqäwi', 'Cambiar idioma': 'Aru mayjt’ayaña', Apariencia: 'Uñnaqawi',
    Automático: 'Wakiskirjama', 'Tema claro': 'Qhana uñnaqawi', 'Tema oscuro': 'Ch’amaka uñnaqawi',
    'Bienvenido a Vaciado Andino': 'Vaciado Andino ukaru suma jutäwi',
    'Pronóstico local para planificar el vaciado con información de tu zona.': 'Kawkhankatam pacha yatiyawimpi vaciado wakicht’añataki.',
    'Elige cómo quieres leer la aplicación. Puedes cambiarlo cuando quieras.': 'Kawkïr arumpi ullañsa munta uk ajllma. Kawkha pachas mayjt’ayasma.',
    'Idioma de lectura': 'Ullañataki aru', 'Puedes cambiarlo cuando quieras.': 'Munäwi ukhamarjamaw mayjt’ayasma.',
    'Desde la costa hasta los Andes y la Amazonía': 'Quta thiyata Andes ukhamaraki Amazonía kama',
    'Los nombres de lugares y las unidades se mantienen como fueron registrados.': 'Uraqin sutipa ukhamaraki chimpunakax qillqatäpk ukhamakïniwa.',
    'Día del pronóstico': 'Pacha yatiyawi urupa', Lectura: 'Ullawi', 'Condiciones favorables': 'Suma pachawa',
    'Requiere medidas de protección': 'Arxatañ wakicht’aña', 'Conviene mover la fecha u hora': 'Uru jan ukax pach mayjt’ayaña',
    'No quedan franjas de trabajo para este día.': 'Jichha urunx irnaqañ pachax tukusxiwa.',
    'La mañana ofrece la mejor oportunidad.': 'Alwax juk’amp askïspawa.', 'La tarde ofrece la mejor oportunidad.': 'Jayp’ux juk’amp askïspawa.',
    'Hay franjas utilizables con medidas de protección.': 'Arxatañamp irnaqañ pachanakax utjiwa.',
    'Condiciones de riesgo detectadas.': 'Jan wali pachanakaw jikxatasi.', 'Sin franja': 'Pachax janiw utjkiti',
    'Ventana horaria recomendada': 'Iwxt’at pacha', 'Mejor franja disponible': 'Jichha utjki uka aski pacha',
    'Ventana recomendada': 'Iwxt’at pacha', 'Hora local, UTC−5': 'Aka chiqan pacha, UTC−5',
    Temperatura: 'Junt’u', Viento: 'Thaya', Altitud: 'Alaya', Humedad: 'Juyphi uma', 'Punto de obra': 'Irnaqäwi chiqäwi',
    'Lectura del día': 'Jichha urun ullawi', 'Ver checklist completo': 'Taqpach amtawi qillqa uñjaña',
    'Ver checklist': 'Amtawi qillqa uñjaña', 'Revisar pronóstico': 'Pacha yatiyaw uñjaña', 'Consulta rápida': 'Jank’ak jiskt’awi',
    '¿Vacío mañana a las 07:00 o lo muevo?': 'Qharüru 07:00 pachan vaciati, jan ukax mayjt’ayati?', Día: 'Uru',
    'Hora de inicio': 'Qallta pacha', 'Agenda del día': 'Urun lurañanaka', Preparación: 'Wakicht’awi',
    'Ventana favorable': 'Suma pacha', Reevaluar: 'Wasitat uñjaña', 'Protección y curado': 'Arxataña ukhamaraki wañt’ayaña',
    'Condiciones estables': 'Suma pachawa', Estable: 'Suma', Atención: 'Amuyasiña', Riesgo: 'Jan walt’awi',
    'EN VIVO': 'JICHHAX', 'MODELO AIRE': 'AIRE MODELUM', CACHÉ: 'IMATATÄWI', RESPALDO: 'YANAPT’AWI', DEMOSTRACIÓN: 'UÑACHT’AWI',
    Actualizar: 'Machaqachaña', 'Actualizando…': 'Machaqachaskiwa…', 'Exportar resumen': 'Juk’a yatiyaw apaqaña',
    'Fuente:': 'Kawkhatsa:', Emitido: 'Uñstayata', 'Vigente hasta': 'Aka pachakama',
    'Sin conexión con el servicio meteorológico. Se muestran valores de demostración que no corresponden a la obra. No los use para decidir un vaciado.': 'Pacha yatiyawirux janiw jikxataskiti. Uñacht’äwi chimpunakakiwa uñacht’ayasi; janiw uka amtanakampi vaciado amtañamäkiti.',
    'Consultando pronóstico para la ubicación de la obra…': 'Irnaqäwi chiqap pacha yatiyaw thaqhaskiwa…',
    'Los valores meteorológicos son referenciales. La decisión final requiere pronóstico local actualizado, ficha técnica del concreto y supervisión profesional.': 'Pacha chimpunakax yanapt’añatakiwa. Tukuya amtax machaq pacha yatiyäwi, concreto ficha ukhamaraki irpir yatxatir uñjañ munaraki.',
    'La ingresa el usuario; el modelo no la predice. Afecta solo la evaporación estimada.': 'Jumaw uchta; modelox janiw yatiykiti. Tantiyu uma chinkäwirukiw mayjt’ayi.',
    'Umbrales configurables': 'Mayjt’aykañ chimpunaka', 'Riesgo de frío': 'Thayamp jan walt’awi',
    'Evaporación est.': 'Chinkiri uma tantiyu', 'GFS vs Downscaling 3 km': 'GFS ukhamaraki 3 km-man jisk’achata',
    'Línea de tiempo horaria': 'Sapa pachan saräwi', 'Ranking de franjas de 3 horas': 'Kimsa pachan aski wakichäwi',
    'No hay franjas dentro de la jornada restante.': 'Qhipa irnaqäwi pachanx janiw wakichäwinakax utjkiti.',
    'Evaporación en kg/m²/h. Se guardan en este dispositivo.': 'Uma chinkäwi kg/m²/h ukana. Aka dispositivon imata.',
    'Downscaling localizado en su obra': 'Irnaqäwiman jisk’achata', 'Nombre de la obra': 'Irnaqäwi suti',
    Localidad: 'Marka', Latitud: 'Latitud', Longitud: 'Longitud', 'Altitud (m s.n.m.)': 'Alaya (m s.n.m.)',
    'Tipo de elemento': 'Yä kasta', 'Temperatura estimada de mezcla': 'Misturana junt’u', 'Notas adicionales': 'Yaqha qhanañchäwi',
    'Ubicación en mapa': 'Mapa uñstawipa', 'Usar GPS': 'GPS apnaqaña', 'Obtener altitud': 'Alaya tupaña', Editar: 'Mayjt’ayaña',
    Amplitud: 'Taypi jalja', Pico: 'Juk’amp', DESACTUALIZADO: 'Machu',
    'Ingrese el nombre de la obra.': 'Irnaqäwi sutipa uchma.', 'Latitud entre −90 y 90.': 'Latitud −90 ukat 90 taypina.',
    'Longitud entre −180 y 180.': 'Longitud −180 ukat 180 taypina.', 'Altitud entre 0 y 6 800 m.': 'Alaya 0 ukat 6 800 m taypina.',
    'Entre −5 y 45 °C.': '−5 ukat 45 °C taypina.', Intermedio: 'Taypïri',
    'Rango del día': 'Urun jaljapa', 'Mínima 15:00': 'Jisk’a 15:00 pachan',
    Primario: 'Nayrïri', Secundario: 'Payïri', Ghost: 'Ghost',
    Paleta: 'Saminaka', 'Badge de estado': 'Kankañ chimpüwi', Botones: 'Llimt’añanaka',
    'Franja horaria': 'Pacha jalja', 'Input de temperatura': 'Junt’u yatiyawi', 'Tooltip técnico': 'Yatiyäwi qhanañchäwi',
    'Tarjeta de métrica': 'Tupu chimpüwi', 'Pantalla 01 · versión móvil 390 px': 'Pantalla 01 · celular 390 px',
    'Temperatura horaria: GFS frente a modelo local': 'Sapa pachan junt’u: GFS ukhamarak aka modelo',
    'T aire (°C)': 'Wayra T (°C)', 'HR (%)': 'Uma (%)', 'Evap. (kg/m²/h)': 'Uma chinkäwi (kg/m²/h)',
    'Evaporación con la ecuación de Uno [pendiente de verificación frente a norma técnica]. Lluvia, radiación solar y nubosidad no están incluidas. La mejor franja se busca dentro de la jornada.': 'Uno ecuación ukamp uma chinkäwi [norma técnica uñakipäwi suyt’ata]. Jallu, inti qhana, phuyunakax janiw uñt’ayaskiti. Aski pachax irnaqäwi taypin thaqhatawa.',
    'Guardar obra': 'Irnaqäwi imaña', Cancelar: 'Chhaqtayaña', Eliminar: 'Chhaqtayaña', Cerrar: 'Jist’antaña',
    'Checklist de vaciado': 'Vaciado amtawi qillqa', 'Antes del vaciado': 'Vaciado janïra',
    'Durante el vaciado': 'Vaciado lurkasina', 'Después del vaciado': 'Vaciado tukuyasina', Avance: 'Nayraqatar saraña',
    'Confirmar pronóstico local vigente': 'Jichha pacha yatiyaw chiqapa uñjaña',
    'Revisar la ficha técnica del concreto': 'Concreto ficha técnica uñjaña',
    'Tiempo de fraguado, aditivos y rango de temperatura de colocación.': 'Q’allañ pacha, yapxatatanaka ukhamaraki uchäwi junt’u chimpunaka.',
    'Confirmar mixer, cuadrilla y hora de llegada': 'Mixer, irnaqirinaka ukhamaraki purïwi pacha chiqapa uñjaña',
    'Registrar temperatura del aire y del concreto cada hora': 'Sapa pachan wayra ukhamaraki concreto junt’u chimpunaka qillqaña',
    'Iniciar curado según el plan de calidad': 'Aski wakichäwi uñtasina wañt’ayaña qalltaña',
    'Anotar condiciones en el cuaderno de obra': 'Irnaqäwi pankan pachanaka qillqaña',
    'Preparar medios de protección térmica previstos en el plan de calidad': 'Aski wakichäwin uñt’ayata junt’u arxatañ wakicht’aña',
    'Verificar que agregados, agua y base no presenten hielo': 'Yaqha yänaka, uma, uraqina juyphi jan utjatapa uñjaña',
    'Evaluar barreras cortaviento y humedecer la base antes de colocar': 'Thaya jark’aqiri uñjaña, janïr uchkasax uraqi umachaña',
    'Tener a disposición el método de curado inmediato (membrana, láminas o aspersión)': 'Jank’ak wañt’ayañ wakichäwi wakicht’aña',
    'Observar viento en la superficie de la losa': 'Losana patapan thay uñjaña',
    'El viento del modelo es a 10 m, no a nivel de la losa.': 'Modelon thayax 10 m-n tupuyatawa, losana patapan janiwa.',
    'Use “Exportar resumen” para adjuntar fuente, hora de emisión y vigencia.': '“Juk’a yatiyaw apaqaña” apnaqasa kawkhatsa, pacha ukhamaraki qhipa pacha qillqaña.',
    'Las medidas de protección las define el ingeniero responsable según las normas aplicables [verificar norma técnica peruana de concreto en clima frío y cálido]. Esta lista informa condiciones; no ordena acciones.': 'Arxatañ wakichäwinak irpir ingenierow kamachi. Aka qillqax pachat yatiyi; janiw lurañanak kamachkiti.',
    'Apoyo a la planificación; no sustituye la decisión del ingeniero responsable.': 'Wakicht’äwir yanapt’i; irpir ingenieron amtarux janiw lantintkiti.',
    'Comparar el mismo proyecto en dos ubicaciones': 'Mä pachpa wakichäwi pä chiqan kikipt’ayaña',
    'Registrar una segunda ubicación a distinta altitud para comparar frío, evaporación y mejor franja.': 'Mayni uraqi yaqha alayaru qillqaña, thayaru, ch’amakt’awiru ukhamaraki aski pacha kikipt’ayañataki.',
    'Obra A · activa': 'A irnaqäwi · jichha', 'Obra B · comparar con': 'B irnaqäwi · kikipt’ayaña',
    'Mejor franja': 'Aski pacha', 'Lectura comparada': 'Kikipt’at ullawi', 'Temperatura mínima': 'Jisk’a junt’u',
    'Horas favorables': 'Aski pachanaka', 'Evap. máx.': 'Juk’amp uma chinkäwi',
    'Resumen para el cuaderno de obra': 'Irnaqäwi pankan juk’a yatiyäwi', 'Descargar PDF': 'PDF apaqaña',
    'Copiar texto': 'Qillqa copiaña', Copiado: 'Copiata',
    'compare.summary': '{name} {altitude}. Jisk’a junt’upax {tempDifference} °C, A irnaqäwimp chikachata; {favorableHours} suma pacha juk’ampi jan ukax juk’ampi juk’a utji.',
    'más arriba': 'juk’amp alaya', 'más abajo': 'juk’amp aynacha', 'a la misma altitud': 'kikipa alaya',
    'Saltar al contenido': 'Jach’a yatiyäwir saraña',
    FAVORABLE: 'ASKI', INTERMEDIO: 'TAYPÏRI', REVISAR: 'UÑAKIPAÑA',
    'Registro de obra': 'Irnaqäwi qillqanta', 'Editar obra': 'Irnaqäwi mayjt’ayaña',
    'Los datos del sitio determinan el pronóstico localizado y el cálculo de riesgos.': 'Irnaqäwi chiqana yatiyäwipaw pacha yatiyäwi ukhamaraki jan walt’äwi tupuwi wakichi.',
    'Ingrese coordenadas válidas': 'Chiqa coordenadanaka uchma',
    'Altitud del terreno completada. Verifíquela con el plano de la obra.': 'Uraqin alayapax phuqhatawa. Irnaqäwi plano ukamp chiqapa uñjaña.',
    'No se pudo consultar la altitud. Ingrésela manualmente.': 'Alaya jiskt’awix janiw atiskänti. Amparamp uchma.',
    'GPS no disponible en este dispositivo.': 'Aka dispositivon GPS ukax janiw utjkiti.',
    'Buscando señal GPS…': 'GPS señal thaqhaskiwa…',
    'Coordenadas y altitud completadas por GPS.': 'GPS ukaw coordenadanaka ukhamarak alaya phuqhachi.',
    'No se pudo obtener la ubicación. Ingrese los datos manualmente.': 'Uraqi jikxatañax janiw atiskänti. Yatiyäwinaka amparamp uchma.',
    '¿Eliminar esta obra?': '¿Aka irnaqäwi chhaqtayañ munta?',
    'Alternativa': 'Yaqha ajlliwi', 'ref. a 10 m': '10 m-n tupuyata', 'viento referencial a 10 m': 'thaya 10 m-n tupuyata',
    'MEJOR FRANJA': 'ASKI PACHA', AHORA: 'JICHHAX',
    'h de jornada': 'h irnaqäwita',
    'Los valores de viento se muestran como referencia.': 'Thaya chimpunakax yanapt’añatakikiwa.',
    'Tendencia up': 'Alay saräwi', 'Tendencia down': 'Aynach saräwi', 'Tendencia flat': 'Kikpa saräwi',
    'No se pudo sincronizar las obras con el backend; se conservaron en este navegador.': 'Backend ukamp irnaqäwinaka mayachañax janiw atiskänti; aka navegadoran imata.',
    'No se pudo guardar la obra en el backend; el cambio quedó solo en este navegador.': 'Backend ukar irnaqäwi imañax janiw atiskänti; mayjt’awix aka navegadorankiwa.',
    'No se pudo eliminar la obra del backend; no se quitó de la lista.': 'Backend ukat irnaqäwi chhaqtayañax janiw atiskänti; listat janiraw apsutäkiti.',
    'No se pudo sincronizar la configuración de la obra.': 'Irnaqäwi wakichäwinak mayachañax janiw atiskänti.',
    'No se pudo generar el PDF desde el backend. El resumen sigue disponible para imprimir desde el navegador.': 'PDF lurañax janiw atiskänti. Juk’a yatiyäw navegadoran imprimiñatakix utjaskakiwa.',
    'control.reading': 'Misturana {mix} °C ukhamäpan, {window} pachan jisk’a junt’ux {min} °C, uma chinkäwix {evap} kg/m²/h, thayax {wind} km/h ukawa. Urux {low}–{high} °C; umax {humidity} %-kama juk’apt’i, juk’amp thayax {hour} pachan {peak} km/h ukawa.',
    'control.noWindow': 'Jichhürutaki wakichat irnaqäwi pachax tukusxiwa. Qharürutaki pacha yatiyaw uñjaña.',
    'control.quickQuestion': '¿{when}-pachanw vaciado lurañaja, jan ukax mayjt’ayañaja?',
    'quick.window': 'Kimsa pachan: jisk’a junt’u {min} °C, juk’amp uma chinkäwi {evap} kg/m²/h, juk’amp thaya {wind} km/h.',
    'agenda.pourUntil': '{hour}-kama vaciado',
    'agenda.wind': '15:00 pachan {speed} km/h thaya: patxar arxataña.',
    'Temperatura y evaporación dentro de los umbrales configurados.': 'Junt’u ukhamaraki uma chinkäwix wakichat chimpunakan manqhan jikxatasi.',
    'Al menos un indicador está en nivel intermedio.': 'Mä chimpux taypïri patan jikxatasi.',
    'Al menos un indicador supera el umbral de revisión.': 'Mä chimpux uñakipañ chimpwa jilxatayi.',
    'Encofrado, acero, mezcla y cuadrilla': 'Encofrado, acero, misturana, irnaqirinaka',
    'Contrastar con pronóstico actualizado': 'Machaq pacha yatiyawimpi kikipt’aña',
    'Mantener curado húmedo': 'Uma wañt’ayañaru waqaychaña',
    'Sin agenda: no quedan franjas de trabajo hoy.': 'Jichhürux janiw irnaqäwi pachax utjkiti.',
    'Los ítems con etiqueta se agregan según las condiciones previstas.': 'Chimpumpi yänakax pacha yatiyaw uñtasaw yapxatasi.',
    'Avance del checklist': 'Amtawi qillqana nayrar sarañapa',
    'POR RIESGO DE FRÍO': 'THAYAMPI JAN WALT’AWI',
    'POR EVAPORACIÓN': 'UMA CHINKÄWIRAYKU',
    'Mínima en la franja {min} °C; umbral de revisión {threshold} °C.': 'Pachan jisk’a junt’ux {min} °C; uñakipañ chimpux {threshold} °C.',
    'Mínima nocturna prevista {min} °C.': 'Aruman jisk’a junt’u tantiyux {min} °C.',
    'Evaporación máx. del día {evap} kg/m²/h; viento pico {wind} km/h.': 'Urun juk’amp uma chinkäwix {evap} kg/m²/h; juk’amp thayax {wind} km/h.',
    'Sugerido a las {time}.': '{time} pachan lurañ iwxt’ata.',
    'Emitido {time}; contrastar si tiene más de {hours} h.': '{time} pachan uñstayata; {hours} pachat sipan machaqaptati kikipt’aña.',
    'Franja sugerida {start} — {end}.': 'Iwxt’at pacha {start} — {end}.',
    'Medir la temperatura de la mezcla y compararla con la ingresada ({mix} °C)': 'Misturana junt’u tupaña, qillqatamp kikipt’aña ({mix} °C)',
    'Revisar encofrado, acero y limpieza del elemento ({element})': 'Encofrado, acero ukhamaraki yä q’umachata uñjaña ({element})',
  },
}

interface I18nContextValue {
  locale: Locale
  setLocale: (locale: Locale) => void
  theme: ThemePreference
  setTheme: (theme: ThemePreference) => void
  t: (key: string, values?: Values) => string
}

const I18nContext = createContext<I18nContextValue | null>(null)
const LOCALE_KEY = 'va.locale'
const THEME_KEY = 'va.theme'

function readLocale(): Locale {
  try {
    const stored = localStorage.getItem(LOCALE_KEY)
    if (stored === 'es' || stored === 'qu' || stored === 'ay') return stored
    const language = navigator.language.toLowerCase()
    if (language.startsWith('ay')) return 'ay'
    if (language.startsWith('qu')) return 'qu'
  } catch { /* localStorage may be unavailable */ }
  return 'es'
}

function readTheme(): ThemePreference {
  try {
    const stored = localStorage.getItem(THEME_KEY)
    if (stored === 'light' || stored === 'dark' || stored === 'system') return stored
  } catch { /* localStorage may be unavailable */ }
  return 'system'
}

export function I18nProvider({ children }: { children: ReactNode }) {
  const [locale, setLocaleState] = useState<Locale>(readLocale)
  const [theme, setThemeState] = useState<ThemePreference>(readTheme)

  const setLocale = (next: Locale) => {
    setLocaleState(next)
    try { localStorage.setItem(LOCALE_KEY, next) } catch { /* localStorage may be unavailable */ }
  }
  const setTheme = (next: ThemePreference) => {
    setThemeState(next)
    try { localStorage.setItem(THEME_KEY, next) } catch { /* localStorage may be unavailable */ }
  }

  useEffect(() => {
    document.documentElement.lang = locale === 'qu' ? 'qu-PE' : locale === 'ay' ? 'ay-PE' : 'es-PE'
  }, [locale])

  useEffect(() => {
    const media = window.matchMedia('(prefers-color-scheme: dark)')
    const update = () => {
      const dark = theme === 'dark' || (theme === 'system' && media.matches)
      document.documentElement.classList.toggle('theme-dark', dark)
      document.documentElement.dataset.theme = dark ? 'dark' : 'light'
    }
    update()
    media.addEventListener('change', update)
    return () => media.removeEventListener('change', update)
  }, [theme])

  const value = useMemo<I18nContextValue>(() => ({
    locale,
    setLocale,
    theme,
    setTheme,
    t: (key, values) => {
      const translated = catalogs[locale][key] ?? key
      return values ? translated.replace(/\{(\w+)\}/g, (_match, name: string) => String(values[name] ?? '')) : translated
    },
  }), [locale, theme])

  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>
}

export function useI18n() {
  const context = useContext(I18nContext)
  if (!context) throw new Error('useI18n debe usarse dentro de I18nProvider')
  return context
}