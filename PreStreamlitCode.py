import matplotlib.pyplot as plt
import numpy as np
import time


dt_init=0.001 #La magnitud de las diviones del tiempo de analisis
t_o=0         #S Tiempo inicial de analisis
t_f=100       #S Tiempo final de analisis

#   Parametros de altura, velocidad y aceleracion segun cada metodo;
#   F => FOWARDS
#   B => BACKWARDS
#  RK => Runge Kutta 4
  
velocidad_inicial=0
posicion_inicial=0
tiempos=np.arange(t_o, t_f, dt_init)
len_temp=len(tiempos)

speed=np.zeros(len_temp)
height=np.zeros(len_temp)
speedB=np.zeros(len_temp)
heightB=np.zeros(len_temp)
speedF=np.zeros(len_temp)
heightF=np.zeros(len_temp)
speed_RK = np.zeros(len_temp)
height_RK = np.zeros(len_temp)
height_2do = np.zeros(len_temp)             
acceleration_RK = np.zeros(len_temp)
acceleration = np.zeros(len_temp)
accelerationF = np.zeros(len_temp)
accelerationB = np.zeros(len_temp)

speed[0]=velocidad_inicial
height[0]=posicion_inicial
speedF[0]=velocidad_inicial
heightF[0]=posicion_inicial
speedB[0]=velocidad_inicial
heightB[0]=posicion_inicial
speed_RK[0] =velocidad_inicial
height_RK[0] = posicion_inicial
height_2do[0] = posicion_inicial

#  Parametros fisicos (torque, resistencia, gravedad y masas)

last_time=0
traccion_motor=500 #Newtons
Thrust=np.full(len_temp,traccion_motor) 

#resistencia
Drag=np.zeros(len_temp)

gravedad=9.81  #constante gravitatoria
rho=1.25       #densidad
Cd=0.65        #coeficiente de resistencia
A_w=0.0078     #area transversal 

                          #Masa
masa_0_prop=0.75          #KG masa inicial
masa_seca=3               #KG masa cohete(constante siempre)
m_punto=0.25              #KG/s variacion de la masa (kg/s)
                          #masa total
masa_tiempo=np.zeros(len_temp)
                          #fijamos el valor inicial de la masa
masa_tiempo[0]=masa_0_prop+masa_seca

# variables referidas al calculo de los errores

v_a=np.zeros(len_temp)
v_b=np.zeros(len_temp)
v_c=np.zeros(len_temp)


error_v_abs_fwd=np.zeros(len_temp)
error_v_rel_fwd=np.zeros(len_temp)
error_v_abs_back=np.zeros(len_temp)
error_v_rel_back=np.zeros(len_temp)
error_v_abs_central=np.zeros(len_temp)
error_v_rel_central=np.zeros(len_temp)

error_pos_abs_fwd=np.zeros(len_temp)
error_pos_rel_fwd=np.zeros(len_temp)
error_pos_abs_back=np.zeros(len_temp)
error_pos_rel_back=np.zeros(len_temp)
error_pos_abs_central=np.zeros(len_temp)
error_pos_rel_central=np.zeros(len_temp)
error_pos_abs_2do=np.zeros(len_temp)
error_pos_rel_2do=np.zeros(len_temp)

#------Diferencias finitas hacia adelante-----------------------------

def diferencias_adelanto(dt):

    """
    
    in:  dt (float).
    out: actualiza altura, velocidad y aceleración.
    obj: calcula mediante diferencias finitas hacia adelante los parametros del movimiento.
    
    """

    global inicio_fwd
    inicio_fwd = time.perf_counter()
    for i in range(len_temp):
        masa_tiempo[i+1]=masa_tiempo[i]-m_punto*dt

        if masa_tiempo[i]<=masa_seca:
            masa_tiempo[i+1]=masa_seca
            Thrust[i+1]=0

        Drag[i]=0.5*rho*A_w*speedF[i]*np.abs(speedF[i])*Cd

        #velocidad diferencias finitas adelanto
        heightF[i+1] = heightF[i] + speedF[i]*dt
        speedF[i+1] = speedF[i] + ((Thrust[i] - Drag[i]) / masa_tiempo[i] - gravedad) * dt
        accelerationF[i] = ((Thrust[i] - Drag[i]) / masa_tiempo[i] - gravedad)


        #calculo aterrizaje
        if heightF[i+1]<posicion_inicial:
            global last_time
            last_time=i*dt
            global fin_fwd
            fin_fwd = time.perf_counter()
            break

#------Diferencias finitas hacia atras-----------------------------

def cuadratica(a,b,c):
   
  """
  
  in:  a, b, c (float): coeficientes de la ecuación cuadrática.
  out: devuelve la raíz física de la ecuación.
  obj: resuelve una ecuación cuadrática y descarta la raíz espuria.

  """

  v_i_mas_uno_2= (-b - np.sqrt(b*b-4*a*c))/(2*a)

  return v_i_mas_uno_2

def diferencias_atraso(dt):

    """
    
    in:  dt (float).
    out: actualiza altura, velocidad y aceleración.
    obj: calcula mediante diferencias finitas hacia atras los parametros del movimiento.
    
    """
    
    global inicio_back
    inicio_back = time.perf_counter()
    for i in range(len(tiempos)):

        masa_tiempo[i+1]=masa_tiempo[i]-m_punto*dt

        if masa_tiempo[i]<=masa_seca:
            masa_tiempo[i+1]=masa_seca
            Thrust[i+1]=0

        K=0.5*rho*A_w*Cd

        v_a[i]=-K/masa_tiempo[i+1]
        v_b[i]=-1/dt
        v_c[i]=(Thrust[i+1])/(masa_tiempo[i+1])-gravedad+(speedB[i])/dt

        heightB[i+1] = heightB[i] + speedB[i]*dt

        if speedB[i]>=0:
            speedB[i+1]=cuadratica(v_a[i],v_b[i],v_c[i])
        elif speedB[i]<0:
            speedB[i+1]=cuadratica(-v_a[i],v_b[i],v_c[i])

        accelerationB[i] = ((Thrust[i] - Drag[i]) / masa_tiempo[i] - gravedad)

        if heightB[i+1]<posicion_inicial:
            global last_time
            last_time=i*dt
            global fin_back
            fin_back = time.perf_counter()
            break

#------Diferencias finitas centrales-----------------------------

def diferencias_central(dt):

  """
    
  in:  dt (float).
  out: actualiza altura, velocidad y aceleración.
  obj: calcula mediante diferencias finitas centrales los parametros del movimiento.
    
  """

  global inicio_central
  inicio_central = time.perf_counter()

  #calculamos el primer punto con diferencias hacia adelante

  i=0
  masa_tiempo[i+1]=masa_tiempo[i]-m_punto*dt

  if masa_tiempo[i]<=masa_seca:
    masa_tiempo[i+1]=masa_seca              
    Thrust[i+1]=0                                

    Drag[i]=0.5*rho*A_w*speed[i]*np.abs(speed[i])*Cd

  height[i+1] = height[i] + speed[i]*dt
  speed[i+1] = speed[i] + ((Thrust[i] - Drag[i]) / masa_tiempo[i] - gravedad) * dt
  acceleration[i] = ((Thrust[i] - Drag[i]) / masa_tiempo[i] - gravedad)

  #aca arranca la diferencia central per se.

  for i in range(1,len(tiempos)-1):
    masa_tiempo[i+1]=masa_tiempo[i]-m_punto*dt

    if masa_tiempo[i]<=masa_seca:
      masa_tiempo[i+1]=masa_seca
      Thrust[i+1]=0                               

    if speed[i]>0:
      Drag[i]=0.5*rho*A_w*speed[i]*speed[i]*Cd
    elif speed[i]<0:
      Drag[i]=-0.5*rho*A_w*speed[i]*speed[i]*Cd

    height[i+1] = height[i-1] + 2*speed[i]*dt
    speed[i+1] = speed[i-1] + ((Thrust[i] - Drag[i]) / masa_tiempo[i] - gravedad) *2*dt
    acceleration[i] = ((Thrust[i] - Drag[i]) / masa_tiempo[i] - gravedad)

#filtro de Asselin ------------------------------------------------------
    nu = 0.05
    height[i] = height[i] + nu * (height[i+1] - 2*height[i] + height[i-1])
    speed[i] = speed[i] + nu * (speed[i+1] - 2*speed[i] + speed[i-1])
    acceleration[i] = acceleration[i] + nu * (acceleration[i+1] - 2*acceleration[i] + acceleration[i-1])

    if height[i+1]<posicion_inicial:
      global last_time
      last_time=i*dt
      global fin_central
      fin_central = time.perf_counter()
      break

#------------------------------------------RUNGE KUTTA 4 (Simulara de solucion analitica)----------------------------------------------------------

def runge_kutta_4(dt):

    """
    
    in:  dt (float).
    out: actualiza altura, velocidad y aceleración.
    obj: calcula mediante Runge Kutta 4 los parametros del movimiento (este metodo oficia de solucion analitica).
    
    """

    global inicio_rk4
    inicio_rk4 = time.perf_counter()
    def masa_RK(t): 
        m_cont = (masa_0_prop + masa_seca) - m_punto * t
        return max(m_cont, masa_seca)

    def empuje_RK(t):
        return traccion_motor if masa_RK(t) > masa_seca else 0.0

    def drag_RK(speed_RK):
        return 0.5 * rho * A_w * Cd * speed_RK * abs(speed_RK)

    def aceleracion_funcion_RK(t, speed_RK):
        T = empuje_RK(t)
        m = masa_RK(t)
        D = drag_RK(speed_RK)
        return (T - D) / m - gravedad

    acceleration_RK[0] = aceleracion_funcion_RK(tiempos[0], speed_RK[0])
    for i in range(len_temp - 1):

        t_i=tiempos[i]

        k1v=aceleracion_funcion_RK(t_i, speed_RK[i])
        k1y=speed_RK[i]

        k2v=aceleracion_funcion_RK(t_i + dt/2, speed_RK[i] + dt/2 * k1v)
        k2y=speed_RK[i] + dt/2 * k1v

        k3v=aceleracion_funcion_RK(t_i + dt/2, speed_RK[i] + dt/2 * k2v)
        k3y=speed_RK[i] + dt/2 * k2v

        k4v=aceleracion_funcion_RK(t_i + dt, speed_RK[i] + dt * k3v)
        k4y=speed_RK[i] + dt * k3v

        speed_RK[i+1]=speed_RK[i] + (dt/6) * (k1v + 2*k2v + 2*k3v + k4v)
        height_RK[i+1]=height_RK[i] + (dt/6) * (k1y + 2*k2y + 2*k3y + k4y)
        acceleration_RK[i+1]=aceleracion_funcion_RK(tiempos[i+1], speed_RK[i+1])

        if height_RK[i+1] < 0:
            global last_time
            last_time = i*dt
            global fin_rk4
            fin_rk4 = time.perf_counter()
            break


#------------------------------------------Calculo de errores----------------------------------------------------------

def errores():
   
    """

    in:  Todos los resultados previos de los parametros del movimiento.
    out: calcula los errores absolutos y relativos de posición y velocidad.
    obj: compara los resultados de los métodos de diferencias finitas con la solución de Runge-Kutta de 4º orden.

    """

    global error_v_rel_fwd
    global error_v_rel_back
    global error_v_rel_central

    error_v_abs_fwd=abs(speedF-speed_RK)
    error_v_rel_fwd=error_v_abs_fwd*100/abs(speed_RK)
    error_v_abs_back=abs(speedB-speed_RK)
    error_v_rel_back=error_v_abs_back*100/abs(speed_RK)
    error_v_abs_central=abs(speed-speed_RK)
    error_v_rel_central=error_v_abs_central*100/abs(speed_RK)
    
    global error_pos_rel_fwd
    global error_pos_rel_back
    global error_pos_rel_central
    global error_pos_rel_2do
    
    error_pos_abs_fwd=abs(heightF-height_RK)
    error_pos_rel_fwd=error_pos_abs_fwd*100/abs(height_RK)
    error_pos_abs_back=abs(heightB-height_RK)
    error_pos_rel_back=error_pos_abs_back*100/abs(height_RK)
    error_pos_abs_central=abs(height-height_RK)
    error_pos_rel_central=error_pos_abs_central*100/abs(height_RK)
    error_pos_abs_2do=abs(height_2do-height_RK)
    error_pos_rel_2do=error_pos_abs_2do*100/abs(height_RK)

#------------------------------------------Calculo de posicion con segundo orden----------------------------------------------------------
    
def diferencias_2do_orden(dt):

    """

    in:  dt (float): paso temporal de integración.
    out: actualiza la posición mediante diferencias de segundo orden.
    obj: calcula mediante diferencias finitas centradas de segundo orden la altitud.

    """

    diferencias_central(dt)
    global inicio_2do
    inicio_2do = time.perf_counter()

    height_2do[1]=height[1]

    for i in range(len_temp):
        masa_tiempo[i+1]=masa_tiempo[i]-m_punto*dt

        if masa_tiempo[i]<=masa_seca:
            masa_tiempo[i+1]=masa_seca
            Thrust[i+1]=0

        Drag[i]=0.5*rho*A_w*speedF[i]*np.abs(speed[i])*Cd
        height_2do[i+1]=2*height_2do[i]-height_2do[i-1]+((Thrust[i] - Drag[i]) / masa_tiempo[i] - gravedad)*dt**2

        if height_2do[i+1]<posicion_inicial:
            global last_time
            last_time=i*dt
            global fin_2do
            fin_2do = time.perf_counter()
            break
   
diferencias_adelanto(dt_init)
diferencias_atraso(dt_init)
diferencias_central(dt_init)
runge_kutta_4(dt_init)
diferencias_2do_orden(dt_init)

errores()

error_v_rms_fwd=np.sqrt(sum((speedF-speed_RK)**2)/len_temp)
print(f"Error RMS velocidad FWD: {error_v_rms_fwd:.2f}")
error_v_rms_back=np.sqrt(sum((speedB-speed_RK)**2)/len_temp)
print(f"Error RMS velocidad BACK: {error_v_rms_back:.2f}")
error_v_rms_central=np.sqrt(sum((speed-speed_RK)**2)/len_temp)
print(f"Error RMS velocidad CENTRAL: {error_v_rms_central:.2f}")

error_pos_rms_fwd=np.sqrt(sum((heightF-height_RK)**2)/len_temp)
print(f"Error RMS altitud FWD: {error_pos_rms_fwd:.2f}")
error_pos_rms_back=np.sqrt(sum((heightB-height_RK)**2)/len_temp)
print(f"Error RMS altitud BACK: {error_pos_rms_back:.2f}")
error_pos_rms_central=np.sqrt(sum((height-height_RK)**2)/len_temp)
print(f"Error RMS altitud CENTRAL: {error_pos_rms_central:.2f}")
error_pos_rms_2do=np.sqrt(sum((height_2do-height_RK)**2)/len_temp)
print(f"Error RMS altitud segundo orden: {error_pos_rms_2do:.2f}")

tiempo_transcurrido_2do = fin_2do - inicio_2do
tiempo_transcurrido_fwd = fin_fwd - inicio_fwd
tiempo_transcurrido_back = fin_back - inicio_back
tiempo_transcurrido_central = fin_central - inicio_central
tiempo_transcurrido_rk4 = fin_rk4 - inicio_rk4
print(f"forward tardó {tiempo_transcurrido_fwd:.4f} segundos en ejecutarse.")
print(f"back tardó {tiempo_transcurrido_back:.4f} segundos en ejecutarse.")
print(f"central tardó {tiempo_transcurrido_central:.4f} segundos en ejecutarse.")
print(f"rungeKutta tardó {tiempo_transcurrido_rk4:.4f} segundos en ejecutarse.")
print(f"2do orden tardó {tiempo_transcurrido_2do:.4f} segundos en ejecutarse.")
