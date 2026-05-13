import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import io
import base64

matplotlib.use('Agg')

def plot_time_series(df, forecast=None, title="Time Series Data"):
    plt.figure(figsize=(10, 5), facecolor='#121212')
    ax = plt.gca()
    ax.set_facecolor('#1e1e1e')
    
    plt.plot(df['timestamp'], df['value'], color='#00d1ff', linewidth=2, label='Observed')
    
    if forecast is not None:
        last_ts = df['timestamp'].iloc[-1]
        forecast_ts = np.arange(last_ts + 1, last_ts + 1 + len(forecast))
        plt.plot(forecast_ts, forecast, color='#ff007a', linestyle='--', linewidth=2, label='Forecast')
        
    plt.title(title, color='white', fontsize=14, pad=20)
    plt.xlabel('Time', color='white')
    plt.ylabel('Value', color='white')
    
    ax.tick_params(colors='white')
    ax.grid(True, linestyle='--', alpha=0.2, color='white')
    for spine in ax.spines.values():
        spine.set_color('#444444')
        
    plt.legend(facecolor='#333333', edgecolor='#444444', labelcolor='white')
    plt.tight_layout()
    
    return fig_to_base64(plt.gcf())

def plot_posterior(phi_samples, phi_prior_mean=0.0, title="Posterior Distribution of φ"):
    plt.figure(figsize=(10, 5), facecolor='#121212')
    ax = plt.gca()
    ax.set_facecolor('#1e1e1e')
    
    plt.hist(phi_samples, bins=50, color='#00d1ff', alpha=0.7, density=True, edgecolor='#121212', label='Posterior')
    
    mean_phi = np.mean(phi_samples)
    plt.axvline(mean_phi, color='#ff007a', linestyle='-', linewidth=2, label=f'Mean: {mean_phi:.4f}')
    
    plt.title(title, color='white', fontsize=14, pad=20)
    plt.xlabel('φ (Autoregressive Coefficient)', color='white')
    plt.ylabel('Density', color='white')
    
    ax.tick_params(colors='white')
    ax.grid(True, linestyle='--', alpha=0.2, color='white')
    for spine in ax.spines.values():
        spine.set_color('#444444')
        
    plt.legend(facecolor='#333333', edgecolor='#444444', labelcolor='white')
    plt.tight_layout()
    
    return fig_to_base64(plt.gcf())

def plot_residuals(residuals, title="Residual Analysis"):
    plt.figure(figsize=(10, 4), facecolor='#121212')
    ax = plt.gca()
    ax.set_facecolor('#1e1e1e')
    
    plt.scatter(range(len(residuals)), residuals, color='#00d1ff', alpha=0.6, s=15)
    plt.axhline(0, color='#ff007a', linestyle='--', linewidth=1)
    
    plt.title(title, color='white', fontsize=14, pad=20)
    plt.xlabel('Observation Index', color='white')
    plt.ylabel('Residual Value', color='white')
    
    ax.tick_params(colors='white')
    ax.grid(True, linestyle='--', alpha=0.1, color='white')
    for spine in ax.spines.values():
        spine.set_color('#444444')
        
    plt.tight_layout()
    return fig_to_base64(plt.gcf())

def get_time_series_buffer(df, forecast=None):
    plot_time_series(df, forecast)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=300, bbox_inches='tight')
    buf.seek(0)
    plt.close()
    return buf

def get_posterior_buffer(phi_samples):
    plot_posterior(phi_samples)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=300, bbox_inches='tight')
    buf.seek(0)
    plt.close()
    return buf

def get_residual_buffer(residuals):
    plot_residuals(residuals)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=300, bbox_inches='tight')
    buf.seek(0)
    plt.close()
    return buf

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight', transparent=False)
    return base64.b64encode(buf.getvalue()).decode('utf-8')
