import numpy as np
from scipy.fft import fft, fftshift, fftfreq, ifft
from scipy.constants import c, pi
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec



#Radar Settings
pulse_width = 10e-6 #m
PRF = 1e3 #Hz
PRT = 1/PRF #seconds
fc = 2e9 #Hz
wavelen = c/fc #m
SNR = -50 #dB signal to noise ratio

max_range = (c * PRT) / 2 #m
max_velocity = (wavelen * PRF) / 4 #m/s

print(f"{max_range} m, {max_velocity} m/s") #prints max range and max velocity for given settings

#Multi target tgts_
tgts = 1 #number of targets
tgts_d = np.array([10000, 20000], dtype=float) #m
tgts_v = np.array([10, 10], dtype=float) #radial velocity, m/s
tgts_tau = (2 * tgts_d) / c #seconds
tgts_fd = (2 * tgts_v) / wavelen #Hz (shift)
#tgts_phi = (np.mod((2 * pi * fc * tgts_tau) - pi, 2 * pi) - pi)



#Signal
np.rect = lambda x: np.where(np.abs(x) <= 0.5, 1, 0) #rectangular function for pulse shaping



#signal sample
N_fast = int(10e4) #Number samples
fasttime, fast_fs = np.linspace(0, PRT, N_fast, retstep=True)


#generate signal
#functional transmit signal
def transmit(time):
    return np.rect((time - pulse_width/2) / pulse_width)




#Noise
def noise(signal,SNR_dB):
    signal_power = np.mean(np.abs(signal)**2)
    SNR_linear = 10**(SNR_dB / 10)
    noise_power = signal_power / SNR_linear

    noise = np.sqrt(noise_power / 2) * (
        np.random.randn(*signal.shape) +
        1j * np.random.randn(*signal.shape)
    )
    return signal + noise


def phase_mod(phase):
    """
    Wrap arbitrary phase to [-pi, pi)
    """
    return np.mod(phase - pi, 2 * pi) - pi

def receive(time, pulse):
    signal = np.zeros((len(time),), dtype=complex)
    for index in range(tgts):
        signal += transmit(time - tgts_tau[index]) * np.exp( -1j * ( 2 * pi * tgts_fd[index] * time + phase_mod( 2 * pi * fc * (2*(tgts_d[index] + tgts_v[index]*pulse*PRT))//c ) ))
    return noise(signal, SNR)



#Matched Filter
def matched(time, pulse):
    return ifft(fft(receive(time, pulse)) * np.conj(fft(transmit(time))))

def pulse_int(time, pulses):
    pulse_int = np.zeros((len(time),), dtype=float)
    for pulse in range(pulses):
        pulse_int += np.abs(matched(time, pulse))
    return pulse_int


#CPI


#create Coherent Processing Interval (CPI)
def build_CPI(time, N_pulses):
    #define horizontal componets (ie matched filters),  Rows = pulses
    CPI_shape = (len(time), N_pulses)
    CPI = np.zeros(CPI_shape, dtype=complex)
    for n in range(N_pulses):
        CPI[:, n] = matched(time, n)
    return CPI


#slowtime FFT
def slowtime_fft(CPI):
    return fftshift(fft(CPI, axis=1), axes=1)


#Processed CPI
def genCPI(time, N_pulses):
    return (slowtime_fft(build_CPI(time, N_pulses)))


    

#Range Doppler Map axis
def RangeDopplerAx(CPI): #CPI after slowtime fft
    
    range_axis = (fasttime * c) / 2

    f_doppler = fftshift(fftfreq(CPI.shape[1], PRT))
    #velocity_axis = (f_doppler * wavelen) / 2
    velocity_axis = f_doppler * c / (2 * fc) #using c/(2*fc) to convert from frequency shift to velocity, which is more accurate for high-speed targets where the Doppler shift is not negligible compared to the carrier frequency.

    return range_axis, velocity_axis


#plot Range Doppler Map

def PlotRDmap(CPI):
    plt.figure(figsize=(10,8))

    RD = np.abs(CPI)

    plt.imshow(
        RD.T,
        extent=[
            RangeDopplerAx(CPI)[0][0], RangeDopplerAx(CPI)[0][-1],
            RangeDopplerAx(CPI)[1][0], RangeDopplerAx(CPI)[1][-1]
        ],
        aspect='auto',
        origin='lower',
        cmap='inferno',
        )


    plt.colorbar(label="Magnitude")
    plt.xlabel("Range (m)")
    plt.ylabel("Radial Velocity (m/s)")
    plt.title("Range–Doppler Map")
    plt.tight_layout()

    plt.show()


PlotRDmap(genCPI(fasttime, 100))

# ───────────────────────────────────────────────
# Generic stacked plotting function
# (for 1-D plots only)
# ───────────────────────────────────────────────

def PlotStacked1D(x, plots, figsize=(12, 7), xlim=None):

    fig, axes = plt.subplots(len(plots), 1, figsize=figsize, sharex=True)

    if len(plots) == 1:
        axes = [axes]

    for ax, p in zip(axes, plots):

        y = p["y"]

        # FORCE: list/tuple of 1D arrays
        if isinstance(y, (list, tuple)):

            for i, yi in enumerate(y):

                yi = np.asarray(yi).ravel()  # ensure 1D

                ax.plot(
                    x,
                    yi,
                    label=p.get("labels", [None]*len(y))[i] if "labels" in p else None
                )

        else:
            ax.plot(x, np.asarray(y).ravel(), label=p.get("label", None))

        ax.set_title(p.get("title", ""))
        ax.set_ylabel(p.get("ylabel", ""))

        if xlim:
            ax.set_xlim(*xlim)

        ax.grid(True)

        if p.get("label") or p.get("labels"):
            ax.legend()

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.show()

def PlotComplex(x, y,
                title="Signal",
                xlabel="Time (s)",
                ylabel="Amplitude",
                xlim=None,
                figsize=(12,5)):

    """
    Plot real, imaginary, and magnitude of a complex signal.

    Parameters
    ----------
    x : ndarray
        x-axis

    y : ndarray
        complex signal

    title : str
        plot title

    xlabel : str
        x-axis label

    ylabel : str
        y-axis label

    xlim : tuple
        x-axis limits

    figsize : tuple
        figure size
    """

    plt.figure(figsize=figsize)

    plt.plot(x, np.real(y), label="Real")
    plt.plot(x, np.imag(y), label="Imag")


    plt.title(title)

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    if xlim is not None:
        plt.xlim(*xlim)

    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()

#picture time



#tx = transmit(fasttime)
#rx = receive(fasttime, 0)
#mf = matched(fasttime, 0)
#p_int = pulse_int(fasttime, 100)

def MF(pulse):
    return matched(fasttime, pulse)

TX_pass = transmit(fasttime) * np.cos(2 * pi * fc * fasttime)


#PlotComplex(fasttime, rx, title="Received Signal", ylabel="Magnitude", xlim=(0, PRT))
#PlotComplex(fasttime, MF(0), title="Matched Filter Output", ylabel="Magnitude", xlim=(0, PRT))
#PlotRDmap(genCPI(fasttime, 200))

def split(complex):
    return [np.real(complex), np.imag(complex)]

#plot received signal
#plt.figure(figsize=(12, 7))
#plt.plot(fasttime, np.real(rx), label="Real Part", color="red")
#plt.plot(fasttime, np.imag(rx), label="Imaginary Part", color="blue")
#plt.title("Received Signal (Baseband)")
#plt.xlabel("Time (s)")
#plt.ylabel("Magnitude")
#plt.xlim(0, PRT)
#plt.grid(True)
#plt.legend()
#plt.tight_layout()
#plt.show()

#plot matched filter output
#plt.figure(figsize=(12, 7))
#plt.plot(fasttime, np.real(MF(0)), label="Real Part", color="red")
#plt.plot(fasttime, np.imag(MF(0)), label="Imaginary Part", color="blue")
#plt.plot(fasttime, np.abs(MF(0)), label="Modulus", color="black", linestyle="--")
#plt.title("Matched Filter Output")
#plt.xlabel("Time (s)")
#plt.ylabel("Magnitude")
#plt.xlim(0, PRT)
#plt.grid(True)
#plt.legend()
#plt.tight_layout()
#plt.show()

#plot pulse integration
#plt.figure(figsize=(12, 7))
#p_int = pulse_int(fasttime, 100)
#plt.plot(fasttime, p_int, color="black")
#plt.title("Pulse Integration (100 pulses)")
#plt.xlabel("Time (s)")
#plt.ylabel("Magnitude")
#plt.xlim(0, PRT)
#plt.grid(True)
#plt.tight_layout()
#plt.show()






def y(t, tau_n=tgts_tau[0], T=pulse_width, omega_D=2*pi*tgts_fd[0], phi_n=phase_mod(2 * pi * fc * tgts_tau[0])):
    t = np.asarray(t)

    inside = np.abs(t - tau_n) < T

    amplitude = (
        (T - np.abs(t - tau_n))
        * np.sqrt(2 * (1 - np.cos(omega_D * T)))
        / (T**2 * omega_D)
    )

    phase = np.exp(
        -1j * omega_D * ((t + tau_n + T) / 2)
    ) * np.exp(-1j * phi_n)

    return np.where(
        inside,
        amplitude * phase,
        0
    )

#plot y
#plt.figure(figsize=(12, 7))
#t = fasttime
#y_signal = y(t)
#plt.plot(t, np.real(y_signal), label="Real Part", color="red")
#plt.plot(t, np.imag(y_signal), label="Imaginary Part", color="blue")
#plt.title("Matched Filter Output")
#plt.xlabel("Time (s)")
#plt.ylabel("Magnitude")
#plt.xlim(0, PRT)
#plt.grid(True)
#plt.legend()
#plt.tight_layout()
#plt.show()






