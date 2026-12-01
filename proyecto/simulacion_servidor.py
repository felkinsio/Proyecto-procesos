"""
Procesos Estocásticos - Proyecto final
Simulación de la carga de un servidor web: proceso de difusión y Monte Carlo

Universidad Distrital Francisco José de Caldas

Ejecutar:  python simulacion_servidor.py
Genera:    figuras/fig1_trayectorias.png, figuras/fig2_validacion_mc.png,
           resultados/*.csv y un resumen en consola.
Todos los resultados son reproducibles gracias a la semilla fija SEMILLA.
"""

import importlib.util
import math
import os
import subprocess
import sys
import time


def asegurar_dependencias():
    """Si falta numpy o matplotlib, los instala automáticamente con pip (solo la primera vez)."""
    faltantes = [p for p in ("numpy", "matplotlib") if importlib.util.find_spec(p) is None]
    if faltantes:
        print(f"Instalando librerías faltantes: {', '.join(faltantes)} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", *faltantes])


asegurar_dependencias()

import numpy as np
import matplotlib

# Ventanas en pantalla: se abren si hay pantalla disponible. Con la opción
# --sin-ventanas (o en un servidor sin pantalla) solo se guardan las figuras en disco.
SIN_PANTALLA = sys.platform.startswith("linux") and not (
    os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
MOSTRAR_VENTANAS = "--sin-ventanas" not in sys.argv and not SIN_PANTALLA
if not MOSTRAR_VENTANAS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 12, "legend.fontsize": 9})

# np.trapezoid existe desde NumPy 2.0; en versiones anteriores se llama np.trapz
trapecio = getattr(np, "trapezoid", None) or np.trapz


def mostrar(fig, archivo, titulo):
    """Guarda la figura (la misma que va en el reporte) y la muestra en una ventana."""
    fig.savefig(archivo, dpi=200)
    print(f"\n>> Figura guardada en {archivo}")
    if MOSTRAR_VENTANAS:
        fig.canvas.manager.set_window_title(titulo)
        print(">> Se abrió una ventana con la gráfica. Ciérrala para continuar...")
        plt.show()
    plt.close(fig)


def phi(z):
    """Función de distribución acumulada de la normal estándar (reemplaza a scipy)."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))

# ---------------------------------------------------------------------------
# 0. Parámetros del modelo
# ---------------------------------------------------------------------------
SEMILLA = 20221020           # semilla fija -> resultados reproducibles
THETA = 1 / 60               # velocidad de reversión a la media [1/s]
SIGMA = 0.04                 # intensidad del ruido [1/sqrt(s)]
T = 600.0                    # ventana de análisis [s]
DT = 0.1                     # paso de Euler-Maruyama [s]
N_PASOS = int(round(T / DT)) # 6000 pasos
t = np.linspace(0.0, T, N_PASOS + 1)  # malla de tiempo (6001 puntos)

CAPACIDAD_REPLICA = 10       # peticiones/s que procesa una réplica
USO_MAX = 0.8                # se satura por encima del 80 % de uso
Z95 = 1.96

os.makedirs("figuras", exist_ok=True)
os.makedirs("resultados", exist_ok=True)


def var_estacionaria(theta=THETA, sigma=SIGMA):
    """Varianza estacionaria teórica del proceso OU: sigma^2 / (2 theta)."""
    return sigma ** 2 / (2 * theta)


def m_base(tt):
    """Curva base de tráfico m(t) [peticiones/s]; pico de 25 en t = 180 s."""
    return 8 + 17 * np.exp(-((tt - 180) / 120) ** 2)


# ---------------------------------------------------------------------------
# 1. Simulación de Ornstein-Uhlenbeck por Euler-Maruyama
# ---------------------------------------------------------------------------
def simular_ou(n_tray, rng, theta=THETA, sigma=SIGMA, guardar_trayectoria=True):
    """
    Simula n_tray trayectorias independientes de dX = -theta X dt + sigma dB.

    Discretización de Euler-Maruyama:
        X_{k+1} = X_k - theta X_k dt + sigma sqrt(dt) Z_k,   Z_k ~ N(0,1)
    (el incremento browniano B_{t+dt} - B_t ~ N(0, dt) se genera como sqrt(dt) Z).

    X_0 ~ N(0, sigma^2/(2 theta)): se arranca en la distribución estacionaria.

    Se vectoriza sobre las trayectorias (todas avanzan juntas en cada paso),
    lo que es mucho más rápido en NumPy que un bucle por trayectoria.

    Si guardar_trayectoria=False solo devuelve X(T); ahorra memoria cuando
    se simulan 10^5 trayectorias y solo interesa el valor final.
    """
    x = rng.normal(0.0, np.sqrt(var_estacionaria(theta, sigma)), size=n_tray)
    a = 1 - theta * DT              # factor determinista de cada paso
    b = sigma * np.sqrt(DT)         # escala del ruido de cada paso
    if not guardar_trayectoria:
        for _ in range(N_PASOS):
            x = a * x + b * rng.standard_normal(n_tray)
        return x
    X = np.empty((n_tray, N_PASOS + 1))
    X[:, 0] = x
    for k in range(N_PASOS):
        X[:, k + 1] = a * X[:, k] + b * rng.standard_normal(n_tray)
    return X


def tasa_peticiones(X):
    """lambda(t) = m(t) exp(X(t)); la exponencial garantiza lambda > 0."""
    return m_base(t) * np.exp(X)


# ---------------------------------------------------------------------------
# Intervalos de confianza
# ---------------------------------------------------------------------------
def ic_media(x, z=Z95):
    """IC de una media: x_barra ± z s/sqrt(N)  (ecuación 3)."""
    n = len(x)
    media = np.mean(x)
    s = np.std(x, ddof=1)
    return media, media - z * s / np.sqrt(n), media + z * s / np.sqrt(n)


def ic_wilson(p_hat, n, z=Z95):
    """Intervalo de Wilson para una proporción (ecuación 4)."""
    centro = p_hat + z ** 2 / (2 * n)
    radio = z * np.sqrt(p_hat * (1 - p_hat) / n + z ** 2 / (4 * n ** 2))
    den = 1 + z ** 2 / n
    return (centro - radio) / den, (centro + radio) / den


# ===========================================================================
# PARTE 1: el tráfico como proceso de difusión
# ===========================================================================
def parte1(rng):
    print("=" * 70)
    print("PARTE 1: tráfico como proceso de difusión (Ornstein-Uhlenbeck)")
    print("=" * 70)
    N = 1000
    X = simular_ou(N, rng)

    # --- Verificación de la varianza estacionaria ---
    v_teo = var_estacionaria()
    err_esperado = np.sqrt(2 / N)
    filas = []
    print(f"Varianza teórica sigma^2/(2 theta) = {v_teo:.5f}")
    print(f"Error relativo esperado ~ sqrt(2/N) = {err_esperado:.4f}")
    for ts in (300, 600):
        k = int(round(ts / DT))
        v_muestral = np.var(X[:, k], ddof=1)
        err_rel = abs(v_muestral - v_teo) / v_teo
        filas.append((ts, v_muestral, v_teo, err_rel, err_esperado))
        print(f"  t = {ts:3d} s: var muestral = {v_muestral:.5f}, "
              f"error relativo = {err_rel:.4f} ({err_rel / err_esperado:.2f} veces sqrt(2/N))")
    np.savetxt("resultados/parte1_varianza.csv", np.array(filas), delimiter=",",
               header="t_s,var_muestral,var_teorica,error_relativo,sqrt_2_sobre_N",
               comments="", fmt="%.6f")

    # --- Figura 1: cinco trayectorias de lambda(t) sobre m(t) ---
    lam = tasa_peticiones(X[:5])
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for i in range(5):
        ax.plot(t, lam[i], lw=0.8, alpha=0.85, label=f"Trayectoria {i + 1}")
    ax.plot(t, m_base(t), "k--", lw=2, label=r"Curva base $m(t)$")
    ax.set_xlabel("Tiempo desde la apertura, $t$ [s]")
    ax.set_ylabel(r"Tasa $\lambda(t)$ [peticiones/s]")
    ax.set_xlim(0, T)
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, loc="upper right")
    fig.tight_layout()

    # --- Efecto de duplicar theta y sigma (varianza y tiempo de correlación) ---
    print("\nSensibilidad a theta y sigma (teórico):")
    for nombre, th, sg in [("base", THETA, SIGMA), ("2 theta", 2 * THETA, SIGMA),
                           ("2 sigma", THETA, 2 * SIGMA)]:
        v = var_estacionaria(th, sg)
        print(f"  {nombre:8s}: var = {v:.4f}, desv. = {np.sqrt(v):.3f}, "
              f"tiempo de correlación 1/theta = {1 / th:.0f} s, "
              f"factor típico e^(2 desv) = {np.exp(2 * np.sqrt(v)):.2f}")

    mostrar(fig, "figuras/fig1_trayectorias.png", "Figura 1 - Trayectorias de la tasa de peticiones")
    return X


# ===========================================================================
# PARTE 2a: validación de Monte Carlo con respuesta conocida
# ===========================================================================
def validacion_mc(rng):
    print("\n" + "=" * 70)
    print("PARTE 2a: validación de Monte Carlo, P(X(600) > 0.2)")
    print("=" * 70)
    umbral = 0.2
    p_exacto = 1 - phi(umbral / math.sqrt(var_estacionaria()))
    print(f"Valor exacto p = 1 - Phi(0.2 / sqrt({var_estacionaria():.4f})) = {p_exacto:.5f}")

    t0 = time.time()
    x600 = simular_ou(10 ** 5, rng, guardar_trayectoria=False)
    print(f"(10^5 trayectorias simuladas en {time.time() - t0:.1f} s)")

    Ns = np.array([10, 100, 1000, 10000, 100000])
    filas = []
    for n in Ns:
        p_hat = np.mean(x600[:n] > umbral)
        lo, hi = ic_wilson(p_hat, n)
        err = abs(p_hat - p_exacto)
        semi = (hi - lo) / 2
        dentro = lo <= p_exacto <= hi
        filas.append((n, p_hat, lo, hi, semi, err, dentro))
        print(f"  N = {n:6d}: p_hat = {p_hat:.5f}, Wilson = [{lo:.5f}, {hi:.5f}], "
              f"semiamplitud = {semi:.5f}, |error| = {err:.5f}, p dentro: {dentro}")
    filas = np.array(filas, dtype=float)
    np.savetxt("resultados/parte2_validacion.csv", filas, delimiter=",",
               header="N,p_hat,wilson_inf,wilson_sup,semiamplitud,error_abs,p_dentro",
               comments="", fmt="%.6f")

    # Pendientes en log-log (ajuste por mínimos cuadrados)
    pend_semi = np.polyfit(np.log10(Ns), np.log10(filas[:, 4]), 1)[0]
    pend_err = np.polyfit(np.log10(Ns), np.log10(np.maximum(filas[:, 5], 1e-12)), 1)[0]
    print(f"Pendiente log-log: semiamplitud = {pend_semi:.3f}, error absoluto = {pend_err:.3f} "
          f"(teórica -0.5)")

    # --- Figura 2: error y semiamplitud frente a N ---
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.loglog(Ns, filas[:, 5], "o-", label=r"Error absoluto $|\hat p_N - p|$")
    ax.loglog(Ns, filas[:, 4], "s-", label="Semiamplitud del intervalo de Wilson")
    ref = filas[0, 4] * np.sqrt(Ns[0] / Ns)
    ax.loglog(Ns, ref, "k--", label=r"Referencia $\propto 1/\sqrt{N}$")
    ax.set_xlabel("Número de repeticiones $N$")
    ax.set_ylabel("Error / semiamplitud [probabilidad]")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="lower left")
    fig.tight_layout()
    mostrar(fig, "figuras/fig2_validacion_mc.png", "Figura 2 - Validación de Monte Carlo")
    return p_exacto, filas, pend_semi, pend_err


# ===========================================================================
# PARTE 2b: saturación del servidor y elección del número de réplicas
# ===========================================================================
def metricas_saturacion(lam, c):
    """Métricas por trayectoria para c réplicas (umbral 8c peticiones/s)."""
    umbral = USO_MAX * CAPACIDAD_REPLICA * c
    sat = lam > umbral
    hubo_sat = sat.any(axis=1)                         # ¿se saturó en algún momento?
    tiempo_sat = sat[:, 1:].sum(axis=1) * DT           # segundos en saturación
    exceso = trapecio(np.maximum(lam - umbral, 0), dx=DT, axis=1)  # ∫(λ-8c)+ dt
    return hubo_sat, tiempo_sat, exceso


def saturacion(rng, theta=THETA, sigma=SIGMA, imprimir=True):
    N = 1000
    # Las mismas 1000 trayectorias se evalúan con cada c (números aleatorios comunes):
    # así las diferencias entre c se deben solo a c y no al azar de cada simulación.
    lam = tasa_peticiones(simular_ou(N, rng, theta, sigma))
    filas = []
    for c in range(2, 8):
        hubo, tsat, exc = metricas_saturacion(lam, c)
        p_hat = hubo.mean()
        w_lo, w_hi = ic_wilson(p_hat, N)
        t_m, t_lo, t_hi = ic_media(tsat)
        e_m, e_lo, e_hi = ic_media(exc)
        filas.append((c, 8 * c, p_hat, w_lo, w_hi, t_m, t_lo, t_hi, e_m, e_lo, e_hi))
    filas = np.array(filas)
    if imprimir:
        print(f"{'c':>2} {'umbral':>6} | {'P(sat)':>7} {'Wilson 95%':>19} | "
              f"{'T sat [s]':>9} {'IC 95%':>17} | {'Exceso [pet]':>12} {'IC 95%':>19}")
        for f in filas:
            print(f"{int(f[0]):>2} {int(f[1]):>6} | {f[2]:7.3f} [{f[3]:.4f}, {f[4]:.4f}] | "
                  f"{f[5]:9.2f} [{f[6]:7.2f}, {f[7]:7.2f}] | "
                  f"{f[8]:12.2f} [{f[9]:8.2f}, {f[10]:8.2f}]")
    return filas


def elegir_replicas(filas, meta=0.05):
    """Menor c cuyo extremo superior de Wilson es menor que la meta."""
    for f in filas:
        if f[4] < meta:
            return int(f[0])
    return None


def ventana_cuadro(filas, c_mc, c_det, pico):
    """Muestra en pantalla el cuadro de métricas por réplica y la decisión final."""
    encabezado = ["c", "Umbral 8c\n[pet/s]", "P(saturación)\n[IC Wilson 95 %]",
                  "Tiempo en saturación [s]\n[IC 95 %]", "Peticiones sobre umbral\n[IC 95 %]"]
    celdas = []
    for f in filas:
        celdas.append([f"{int(f[0])}", f"{int(f[1])}",
                       f"{f[2]:.3f}  [{f[3]:.3f}; {f[4]:.3f}]",
                       f"{f[5]:.2f}  [{f[6]:.2f}; {f[7]:.2f}]",
                       f"{f[8]:.2f}  [{f[9]:.2f}; {f[10]:.2f}]"])
    fig, ax = plt.subplots(figsize=(11, 4.1))
    ax.axis("off")
    ax.set_title("Métricas de saturación por número de réplicas (N = 1000 simulaciones)",
                 fontweight="bold", pad=12)
    tabla = ax.table(cellText=celdas, colLabels=encabezado, loc="upper center",
                     cellLoc="center", colWidths=[0.06, 0.12, 0.26, 0.26, 0.28])
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(10.5)
    tabla.scale(1, 1.9)
    for j in range(len(encabezado)):
        tabla[0, j].set_facecolor("#dfe6f0")
        tabla[0, j].set_height(tabla[0, j].get_height() * 1.4)
    fila_elegida = [i for i, f in enumerate(filas) if int(f[0]) == c_mc][0] + 1
    for j in range(len(encabezado)):
        tabla[fila_elegida, j].set_facecolor("#d6efd6")
        tabla[fila_elegida, j].set_text_props(fontweight="bold")
    p_det = filas[[int(f[0]) for f in filas].index(c_det)][2]
    texto = (f"Decisión (Monte Carlo): c = {c_mc} réplicas, el menor c con extremo superior de "
             f"Wilson < 5 %.\n"
             f"Análisis sin ruido: pico de m(t) = {pico:.0f} pet/s  ->  c = {c_det} réplicas, "
             f"pero con c = {c_det} la probabilidad real de saturación es {p_det:.2f}.")
    ax.text(0.5, 0.02, texto, ha="center", va="bottom", transform=ax.transAxes, fontsize=11,
            bbox=dict(boxstyle="round", facecolor="#fff7e0", edgecolor="#d9b44a"))
    fig.tight_layout()
    mostrar(fig, "figuras/cuadro_saturacion.png", "Cuadro - Saturación y decisión")


def main():
    rng = np.random.default_rng(SEMILLA)

    parte1(rng)
    validacion_mc(rng)

    print("\n" + "=" * 70)
    print("PARTE 2b: saturación del servidor, N = 1000 trayectorias por c")
    print("=" * 70)
    filas = saturacion(rng)
    np.savetxt("resultados/parte2_saturacion.csv", filas, delimiter=",",
               header="c,umbral,p_sat,wilson_inf,wilson_sup,t_sat,t_inf,t_sup,"
                      "exceso,exceso_inf,exceso_sup", comments="", fmt="%.6f")
    c_mc = elegir_replicas(filas)

    # Análisis determinista: ignora el ruido y solo mira el pico de m(t) = 25
    pico = m_base(t).max()
    c_det = int(np.ceil(pico / (USO_MAX * CAPACIDAD_REPLICA)))
    print(f"\nRecomendación Monte Carlo (extremo superior de Wilson < 5 %): c = {c_mc}")
    print(f"Recomendación determinista (pico m = {pico:.1f} pet/s, 8c >= pico): c = {c_det}")
    print(f"Factor de ruido necesario para saturar con c = {c_det}: "
          f"e^X > {8 * c_det / pico:.2f}  ->  X > {np.log(8 * c_det / pico):.3f} "
          f"({np.log(8 * c_det / pico) / np.sqrt(var_estacionaria()):.2f} desviaciones estándar)")
    ventana_cuadro(filas, c_mc, c_det, pico)

    # Experimento adicional: duplicar theta o sigma y ver la probabilidad de saturación
    print("\nSensibilidad (simulada): P(saturación) con theta o sigma duplicados")
    for nombre, th, sg in [("2 theta", 2 * THETA, SIGMA), ("2 sigma", THETA, 2 * SIGMA)]:
        f2 = saturacion(rng, th, sg, imprimir=False)
        texto = ", ".join(f"c={int(f[0])}: {f[2]:.3f}" for f in f2)
        print(f"  {nombre:8s}: {texto}  -> c recomendado = {elegir_replicas(f2)}")


if __name__ == "__main__":
    main()
