import matplotlib.pyplot as plt
import numpy as np
import time

# Todo ESTO SUPONE V_INCIAL = 0 !!
# CUIDADO DESPUÉS SI LO CAMBIAMOS.

dt_init=0.001 #unidades de tiempo
t_o=0   #S tiempo inicial de analisis
t_f=100 #S tiempo final de analisis

velocidad_inicial=0
posicion_inicial=0
tiempos=np.arange(t_o, t_f, dt_init)
len_temp=len(tiempos)

#inicio = time.perf_counter()
#fin = time.perf_counter()
#tiempo_transcurrido = fin - inicio
#print(f"El código tardó {tiempo_transcurrido:.4f} segundos en ejecutarse.")

"""
inicio_fwd:float
inicio_back:float
inicio_central:float
inicio_rk4:float
fin_fwd:float
fin_back:float
fin_central:float
fin_rk4:float
"""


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


last_time=0
#T constante siempre (por ahora)
traccion_motor=500 #Newtons
Thrust=np.full(len_temp,traccion_motor) #Luego relacionar esto con el m punto

#resistencia
Drag=np.zeros(len_temp)

gravedad=9.81  #constante gravitatoria
rho=1.25       #densidad
Cd=0.65        #coeficiente de resistencia
A_w=0.0078     #area transversal

#Masa
masa_0_prop=0.75 #KG masa inicial
masa_seca=3 #KG masa cohete(constante siempre)
m_punto=0.25 #KG/s variacion de la masa (kg/s)
#masa total
masa_tiempo=np.zeros(len_temp)
#fijamos el valor inicial de la masa
masa_tiempo[0]=masa_0_prop+masa_seca

#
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

#------------------------------------------------------------------
#------Diferencias finitas hacia adelante-----------------------------
#------------------------------------------------------------------

def diferencias_adelanto(dt):
    """
        INSERTE AQUI DESCRIPCION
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

#------------------------------------------------------------------
#------Diferencias finitas hacia atras-----------------------------
#------------------------------------------------------------------

def cuadratica(a,b,c):
  """
  te calcula las raices de una cuadratica
  y se fija cual es espurea
  """
  v_i_mas_uno_1= (-b + np.sqrt(b*b-4*a*c))/(2*a)
  v_i_mas_uno_2= (-b - np.sqrt(b*b-4*a*c))/(2*a)
  #print(f"raiz 1:{v_i_mas_uno_1} ------ raiz 2: {v_i_mas_uno_2}")
  #la primera se nota que es la espurea:
  return v_i_mas_uno_2

def diferencias_atraso(dt):
    """
        INSERTE AQUI DESCRIPCION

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

        #velocidad diferencias finitas backward
        heightB[i+1] = heightB[i] + speedB[i]*dt
        #este if esta para cambiarle el signo a la resistencia:
        # v_a es negativo en el segundo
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

#------------------------------------------------------------------
#------Diferencias finitas centrales-----------------------------
#------------------------------------------------------------------

def diferencias_central(dt):
  """
        INSERTE AQUI DESCRIPCION
  """
  global inicio_central
  inicio_central = time.perf_counter()

  #calculamos el primer punto con diferencias hacia adelante
  i=0
  masa_tiempo[i+1]=masa_tiempo[i]-m_punto*dt

  if masa_tiempo[i]<=masa_seca:
    masa_tiempo[i+1]=masa_seca              #Acá cambie el T[i]=0 por T[i+1]=0
    Thrust[i+1]=0                                #Idem con la masa_tiempo


    Drag[i]=0.5*rho*A_w*speed[i]*np.abs(speed[i])*Cd


  #Calculo diferencia central adelanto
  height[i+1] = height[i] + speed[i]*dt
  speed[i+1] = speed[i] + ((Thrust[i] - Drag[i]) / masa_tiempo[i] - gravedad) * dt
  acceleration[i] = ((Thrust[i] - Drag[i]) / masa_tiempo[i] - gravedad)

  #-----------------------------------------
  #aca arranca la diferencia central per se.
  #-----------------------------------------

  for i in range(1,len(tiempos)-1):
    masa_tiempo[i+1]=masa_tiempo[i]-m_punto*dt

    if masa_tiempo[i]<=masa_seca:
      masa_tiempo[i+1]=masa_seca
      Thrust[i+1]=0                               

    if speed[i]>0:
      Drag[i]=0.5*rho*A_w*speed[i]*speed[i]*Cd
    elif speed[i]<0:
      Drag[i]=-0.5*rho*A_w*speed[i]*speed[i]*Cd

    #velocidad diferencias finitas adelanto
    #print(f"velocidad: {v[i]}   posicion: {y[i]}  tiempo:{i*dt}")
    height[i+1] = height[i-1] + 2*speed[i]*dt
    speed[i+1] = speed[i-1] + ((Thrust[i] - Drag[i]) / masa_tiempo[i] - gravedad) *2*dt
    acceleration[i] = ((Thrust[i] - Drag[i]) / masa_tiempo[i] - gravedad)

    #filtro de Asselin ------------------------------------------------------
    nu = 0.05
    height[i] = height[i] + nu * (height[i+1] - 2*height[i] + height[i-1])
    speed[i] = speed[i] + nu * (speed[i+1] - 2*speed[i] + speed[i-1])
    acceleration[i] = acceleration[i] + nu * (acceleration[i+1] - 2*acceleration[i] + acceleration[i-1])
    #-------------------------------------------------------------------------

    if height[i+1]<posicion_inicial:
      global last_time
      last_time=i*dt
      global fin_central
      fin_central = time.perf_counter()
      break

#-----------------------------------------------------------------------------------------------------------------
#------------------------------------------RUNGE KUTTA 4----------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------

def runge_kutta_4(dt):


    global inicio_rk4
    inicio_rk4 = time.perf_counter()
    # --- Fórmula analítica de la masa, reemplazando t por i*dt ---
    def masa_RK(t): 
        m_cont = (masa_0_prop + masa_seca) - m_punto * t
        return max(m_cont, masa_seca)

    # --- Empuje, en función del tiempo (usa la masa analítica) ---
    def empuje_RK(t):
        return traccion_motor if masa_RK(t) > masa_seca else 0.0

    # --- Arrastre, en función de la velocidad ---
    def drag_RK(speed_RK):
        return 0.5 * rho * A_w * Cd * speed_RK * abs(speed_RK)

    # --- Aceleración a(t, v) ---
    def aceleracion_funcion_RK(t, speed_RK):
        T = empuje_RK(t)
        m = masa_RK(t)
        D = drag_RK(speed_RK)
        return (T - D) / m - gravedad

    acceleration_RK[0] = aceleracion_funcion_RK(tiempos[0], speed_RK[0])
    # --- Bucle principal: RK4 ---
    for i in range(len_temp - 1):

        t_i=tiempos[i]

        #calculo constantes
        k1v=aceleracion_funcion_RK(t_i, speed_RK[i])
        k1y=speed_RK[i]

        k2v=aceleracion_funcion_RK(t_i + dt/2, speed_RK[i] + dt/2 * k1v)
        k2y=speed_RK[i] + dt/2 * k1v

        k3v=aceleracion_funcion_RK(t_i + dt/2, speed_RK[i] + dt/2 * k2v)
        k3y=speed_RK[i] + dt/2 * k2v

        k4v=aceleracion_funcion_RK(t_i + dt, speed_RK[i] + dt * k3v)
        k4y=speed_RK[i] + dt * k3v

        # combinación final
        speed_RK[i+1]=speed_RK[i] + (dt/6) * (k1v + 2*k2v + 2*k3v + k4v)
        height_RK[i+1]=height_RK[i] + (dt/6) * (k1y + 2*k2y + 2*k3y + k4y)
        acceleration_RK[i+1]=aceleracion_funcion_RK(tiempos[i+1], speed_RK[i+1])

        if height_RK[i+1] < 0:
            global last_time
            last_time = i*dt
            global fin_rk4
            fin_rk4 = time.perf_counter()
            break


#----------------------------------------------------------------------------------------------------------------------
#------------------------------------------Calculo de errores absolutos----------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------

def errores():
    """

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

    """
    plt.title("Errores absolutos velocidad")
    plt.grid(True)
    plt.ylim(0,1)
    plt.xlim(t_o, last_time)
    plt.plot(tiempos,error_abs_fwd, label="forward", color="red")
    plt.plot(tiempos,error_abs_back,label="backward", color="green")
    plt.plot(tiempos,error_abs_central,label="central", color="blue")
    plt.legend()
    plt.show()

    plt.title("Errores realtivos velocidad (porcentuales) velocidad")
    plt.grid(True)
    plt.ylim(0,100)
    plt.xlim(t_o, last_time)
    plt.plot(tiempos,error_rel_fwd, label="forward", color="red")
    plt.plot(tiempos,error_rel_back,label="backward", color="green")
    plt.plot(tiempos,error_rel_central,label="central", color="blue")
    plt.legend()
    plt.show()
    """
    ################################################################################
    #Altitud
    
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



    """
    plt.title("Errores absolutos altitud")
    plt.grid(True)
    plt.ylim(0,1)
    plt.xlim(t_o, last_time)
    plt.plot(tiempos,error_abs_fwd, label="forward", color="red")
    plt.plot(tiempos,error_abs_back,label="backward", color="green")
    plt.plot(tiempos,error_abs_central,label="central", color="blue")
    plt.legend()
    plt.show()

    plt.title("Errores realtivos (porcentuales) altitud")
    plt.grid(True)
    plt.ylim(0,100)
    plt.xlim(t_o, last_time)
    plt.plot(tiempos,error_rel_fwd, label="forward", color="red")
    plt.plot(tiempos,error_rel_back,label="backward", color="green")
    plt.plot(tiempos,error_rel_central,label="central", color="blue")
    plt.legend()
    plt.show()
    """

#----------------------------------------------------------------------------------------------------------------------
#------------------------------------------Calculo de posicion con segundo orden----------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------
    
def diferencias_2do_orden(dt):
    #descripcion
    diferencias_central(dt)
    global inicio_2do
    inicio_2do = time.perf_counter()

    #primeros dos puntos calculados con diferencia central.
    height_2do[1]=height[1]

    for i in range(len_temp):
        masa_tiempo[i+1]=masa_tiempo[i]-m_punto*dt

        if masa_tiempo[i]<=masa_seca:
            masa_tiempo[i+1]=masa_seca
            Thrust[i+1]=0

        #posicion segundo orden centrado
        Drag[i]=0.5*rho*A_w*speedF[i]*np.abs(speed[i])*Cd
        height_2do[i+1]=2*height_2do[i]-height_2do[i-1]+((Thrust[i] - Drag[i]) / masa_tiempo[i] - gravedad)*dt**2

        #calculo aterrizaje
        if height_2do[i+1]<posicion_inicial:
            global last_time
            last_time=i*dt
            global fin_2do
            fin_2do = time.perf_counter()
            break

def convergencia():
    #tiene que cambiar los dts
    #con eso cambia la lista 'tiempos'
    #luego corre todas las funciones, con la funcion error.
    #guarda cada valor rms y dt
    #repite con el otro dt.
    
    lista_dts=[0.02,0.01,0.005,0.0025,0.00125]
    for i in range(len(lista_dts)):
        diferencias_adelanto()
        diferencias_atraso(dt_init)
        diferencias_central(dt_init)
        runge_kutta_4(dt_init)
        diferencias_2do_orden(dt_init)
        errores()

    return 0
   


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
#---------------------------------------------------------------------------------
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

"""
plt.title("Posicion 2do orden - comparacion")
plt.grid(True)
plt.xlim(t_o, last_time)
plt.plot(tiempos,heightF, label="fwd", color="red")
plt.plot(tiempos,heightB,label="back", color="green")
plt.plot(tiempos,height,label="cent", color="blue")
plt.plot(tiempos,height_2do,label="2do orden", color="black")
plt.plot(tiempos,height_RK,label="runge kutta", color="yellow")


plt.legend()
plt.show()


plt.title("CENTRAL")
plt.grid(True)
plt.xlim(t_o, last_time)
plt.plot(tiempos,speed, label="v cent", color="red")
plt.plot(tiempos,height,label="alt cent", color="green")
plt.plot(tiempos,acceleration,label="accel cent", color="blue")


plt.legend()
plt.show()

plt.title("BACKWARDS")
plt.grid(True)
plt.xlim(t_o, last_time)
plt.plot(tiempos,speedB, label="v back", color="red")
plt.plot(tiempos,heightB,label="alt back", color="green")
plt.plot(tiempos,accelerationB,label="accel back", color="blue")


plt.legend()
plt.show()

plt.title("FORWARD")
plt.grid(True)
plt.xlim(t_o, last_time)
plt.plot(tiempos,speedF, label="v FWD", color="red")
plt.plot(tiempos,heightF,label="alt FWD", color="green")
plt.plot(tiempos,accelerationF,label="accel FWD", color="blue")


plt.legend()
plt.show()

plt.title("RUNGE KUTTA 4")
plt.grid(True)
plt.xlim(0, last_time)
plt.plot(tiempos, speed_RK, label="velocidad", color="red")
plt.plot(tiempos, height_RK, label="altitud", color="green")
plt.plot(tiempos, acceleration_RK, label="aceleracion", color="blue")


plt.legend()
plt.show()


plt.title("COMPARACION")
plt.grid(True)
plt.xlim(0, last_time)
plt.plot(tiempos, speed, label="central", color="red")
plt.plot(tiempos, height, color="red")
plt.plot(tiempos, acceleration, color="red")
plt.plot(tiempos, speedB, label="back", color="green")
plt.plot(tiempos, heightB, color="green")
plt.plot(tiempos, accelerationB, color="green")
plt.plot(tiempos, speedF, label="fwd", color="blue")
plt.plot(tiempos, heightF, color="blue")
plt.plot(tiempos, accelerationF, color="blue")
plt.plot(tiempos, speed_RK, label="RK4", color="yellow")
plt.plot(tiempos, height_RK, color="yellow")
plt.plot(tiempos, acceleration_RK, color="yellow")


plt.legend()
plt.show()
"""