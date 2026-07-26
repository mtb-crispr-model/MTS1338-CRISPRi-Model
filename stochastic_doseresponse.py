import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# ── Gillespie SSA ────────────────────────────────────────────────────────────
def gillespie_run(k1, k_1, k2, k_2, k3, k_proc, kd1, kd2, mu, C0, R0, P0, t_end, seed):
    rng = np.random.default_rng(seed)
    P, C, R = P0, C0, R0
    P_CRISPR, P_RNAP, precursor, mature = 0, 0, 0, 0
    t = 0
    mature_vals = []
    
    while t < t_end:
        rates = [
            k1 * C * P,        # CRISPRi binding
            k_1 * P_CRISPR,    # CRISPRi unbinding
            k2 * R * P,        # RNAP binding
            k_2 * P_RNAP,      # RNAP unbinding
            k3 * P_RNAP,       # transcription
            k_proc * precursor, # processing
            kd1 * precursor,   # precursor deg
            kd2 * mature,      # mature deg
            mu * mature        # growth dilution
        ]
        total = sum(rates)
        if total == 0:
            break
        dt = rng.exponential(1/total)
        t += dt
        if t > t_end:
            break
        r = rng.uniform(0, total)
        cumsum = 0
        for i, rate in enumerate(rates):
            cumsum += rate
            if r <= cumsum:
                if i == 0:   P -= 1; C -= 1; P_CRISPR += 1
                elif i == 1: P_CRISPR -= 1; P += 1; C += 1
                elif i == 2: P -= 1; R -= 1; P_RNAP += 1
                elif i == 3: P_RNAP -= 1; P += 1; R += 1
                elif i == 4: precursor += 1
                elif i == 5: precursor -= 1; mature += 1
                elif i == 6: precursor = max(0, precursor - 1)
                elif i == 7: mature = max(0, mature - 1)
                elif i == 8: mature = max(0, mature - 1)
                break
        mature_vals.append(mature)
    
    return np.mean(mature_vals[-50:]) if len(mature_vals) >= 50 else (mature_vals[-1] if mature_vals else 0)

# ── Parameters ───────────────────────────────────────────────────────────────
k1, k_1 = 1.0, 0.01
k2, k_2 = 0.5, 0.1
k3 = 1.0
k_proc = 0.5
kd1, kd2 = 0.3, 0.2
mu = 0.029
R0, P0 = 10, 1
t_end = 24
n_runs = 500

# ── Sweep [C] from 0 to 200 ──────────────────────────────────────────────────
C_values = np.concatenate([
    np.linspace(0, 5, 8),
    np.linspace(5, 30, 10),
    np.linspace(30, 200, 10)
])
C_values = np.unique(np.round(C_values, 2))

print(f"Running {len(C_values)} concentrations × {n_runs} runs each...")

means = []
cvs = []
time_at_zero = []
max_escapers = []

# Get control baseline
control_vals = [gillespie_run(k1,k_1,k2,k_2,k3,k_proc,kd1,kd2,mu,0,R0,P0,t_end,i) for i in range(n_runs)]
control_mean = np.mean(control_vals)
print(f"Control mean: {control_mean:.3f}")

for j, C0 in enumerate(C_values):
    vals = [gillespie_run(k1,k_1,k2,k_2,k3,k_proc,kd1,kd2,mu,C0,R0,P0,t_end,i+j*n_runs) for i in range(n_runs)]
    m = np.mean(vals)
    s = np.std(vals)
    cv = (s/m*100) if m > 0 else 0
    tz = np.mean([1 if v == 0 else 0 for v in vals]) * 100
    mx = max(vals)
    means.append(m)
    cvs.append(cv)
    time_at_zero.append(tz)
    max_escapers.append(mx)
    print(f"[C]={C0:.1f}: mean={m:.3f}, CV={cv:.1f}%, time@0={tz:.0f}%")

repression = [(1 - m/control_mean)*100 if control_mean > 0 else 0 for m in means]

# ── FIGURE: 3-panel plot ─────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(8, 11))
plt.subplots_adjust(hspace=0.45, bottom=0.12, top=0.93)

# Panel 1: Repression % vs [C]
ax1 = axes[0]
ax1.plot(C_values, repression, 'o-', color='#185FA5', linewidth=2, markersize=5,
         markerfacecolor='white', markeredgewidth=1.5)
ax1.axhline(90, color='#E24B4A', linewidth=1.5, linestyle='--', label='90% threshold')
ax1.set_ylabel('Repression efficiency (%)', fontsize=11)
ax1.set_title('A. Stochastic Repression Efficiency vs [dCas9]', fontsize=11, fontweight='bold')
ax1.set_ylim(0, 105)
ax1.grid(True, alpha=0.3, linestyle=':')
ax1.legend(fontsize=9)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# Panel 2: CV% vs [C]
ax2 = axes[1]
cvs_clean = [min(cv, 500) if means[i] > 0.05 else float('nan') for i, cv in enumerate(cvs)]
ax2.plot(C_values, cvs_clean, 's-', color='#E74C3C', linewidth=2, markersize=5,
         markerfacecolor='white', markeredgewidth=1.5)
ax2.set_ylim(0, 550)
ax2.set_ylabel('Coefficient of Variation (%)', fontsize=11)
ax2.set_title('B. Noise Amplification (CV%) vs [dCas9]', fontsize=11, fontweight='bold')
ax2.grid(True, alpha=0.3, linestyle=':')
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.annotate('CV rises as repression\napproaches threshold',
             xy=(C_values[10], cvs_clean[10]),
             xytext=(60, 150),
             arrowprops=dict(arrowstyle='->', color='gray'), fontsize=9)

# Panel 3: Time at zero vs [C]
ax3 = axes[2]
ax3.plot(C_values, time_at_zero, '^-', color='#27AE60', linewidth=2, markersize=5,
         markerfacecolor='white', markeredgewidth=1.5)
ax3.axhline(90, color='#E24B4A', linewidth=1.5, linestyle='--', alpha=0.6)
ax3.set_xlabel('[dCas9] initial concentration (nM)', fontsize=11)
ax3.set_ylabel('Time at zero molecules (%)', fontsize=11)
ax3.set_title('C. Fraction of Time at Zero MTS1338 vs [dCas9]', fontsize=11, fontweight='bold')
ax3.set_ylim(0, 105)
ax3.grid(True, alpha=0.3, linestyle=':')
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)

fig.suptitle('Stochastic Dose-Response Analysis of MTS1338 CRISPRi Repression\n(Gillespie SSA, 100 runs per concentration)',
             fontsize=12, fontweight='bold')

fig.text(0.5, 0.02,
    'Figure 10. Stochastic dose-response analysis across 0–200 nM dCas9. Panel A: repression efficiency.\n'
    'Panel B: coefficient of variation (CV%) showing noise amplification near the repression threshold.\n'
    'Panel C: fraction of simulation time at zero mature MTS1338 molecules per cell.',
    ha='center', va='bottom', fontsize=9, style='italic')

outpath = r'C:/Users/Kids/OneDrive/Desktop/Figure10_stochastic_doseresponse.png'
plt.savefig(outpath, dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.3)
print(f"\nSaved to: {outpath}")
print("Done!")