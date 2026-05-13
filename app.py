from flask import Flask, render_template, request, redirect, url_for, session, send_file, flash
import pandas as pd
import numpy as np
import io
import os
import json
import datetime
from data import generate_ar1_data, prepare_lagged_data, validate_csv
from model import BayesianAR1
from plots import plot_time_series, plot_posterior, plot_residuals, get_time_series_buffer, get_posterior_buffer, get_residual_buffer
from report import generate_pdf_report

app = Flask(__name__)
app.secret_key = os.urandom(24)


OUTPUT_DIR = 'outputs'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate():
    phi = float(request.form.get('phi', 0.7))
    sigma = float(request.form.get('sigma', 1.0))
    n_points = int(request.form.get('n_points', 100))
    
    df = generate_ar1_data(phi, sigma, n_points)
    

    file_id = os.urandom(8).hex()
    filename = f"data_{file_id}.json"
    filepath = os.path.join(OUTPUT_DIR, filename)
    df.to_json(filepath)
    
    session['data_file'] = filename
    return redirect(url_for('analyze'))

@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        flash('No file part', 'error')
        return redirect(url_for('index'))
    
    file = request.files['file']
    if file.filename == '':
        flash('No selected file', 'error')
        return redirect(url_for('index'))
    
    if file:
        try:
            df = pd.read_csv(file)
            is_valid, error = validate_csv(df)
            if not is_valid:
                flash(error, 'error')
                return redirect(url_for('index'))
            

            file_id = os.urandom(8).hex()
            filename = f"data_{file_id}.json"
            filepath = os.path.join(OUTPUT_DIR, filename)
            df.to_json(filepath)
            
            session['data_file'] = filename
            return redirect(url_for('analyze'))
        except Exception as e:
            flash(f"Error processing CSV: {str(e)}", 'error')
            return redirect(url_for('index'))

@app.route('/analyze')
def analyze():
    if 'data_file' not in session:
        return redirect(url_for('index'))
    
    data_path = os.path.join(OUTPUT_DIR, session['data_file'])
    if not os.path.exists(data_path):
        return redirect(url_for('index'))
        
    df = pd.read_json(data_path)
    X, y = prepare_lagged_data(df)
    

    model = BayesianAR1()
    model.fit(X, y)
    

    stats = model.get_summary(X, y)
    phi_samples, _ = model.sample_posterior()
    

    forecast_steps = 10
    last_val = df['value'].iloc[-1]
    forecast = model.forecast(last_val, steps=forecast_steps)
    

    ts_plot = plot_time_series(df, forecast=forecast)
    post_plot = plot_posterior(phi_samples)
    resid_plot = plot_residuals(np.array(stats['residuals']))
    

    results_id = os.urandom(8).hex()
    results_filename = f"results_{results_id}.json"
    results_path = os.path.join(OUTPUT_DIR, results_filename)
    
    analysis_results = {
        'stats': stats,
        'phi_samples': phi_samples.tolist(),
        'forecast': forecast.tolist()
    }
    with open(results_path, 'w') as f:
        json.dump(analysis_results, f)
    
    session['results_file'] = results_filename
    
    return render_template('results.html', 
                           stats=stats, 
                           ts_plot=ts_plot, 
                           post_plot=post_plot,
                           resid_plot=resid_plot,
                           n_points=len(df))

@app.route('/download_report')
def download_report():
    if 'data_file' not in session or 'results_file' not in session:
        return redirect(url_for('index'))
    
    data_path = os.path.join(OUTPUT_DIR, session['data_file'])
    results_path = os.path.join(OUTPUT_DIR, session['results_file'])
    
    if not os.path.exists(data_path) or not os.path.exists(results_path):
        return redirect(url_for('index'))
        
    df = pd.read_json(data_path)
    with open(results_path, 'r') as f:
        analysis_results = json.load(f)
        
    stats = analysis_results['stats']
    phi_samples = np.array(analysis_results['phi_samples'])
    forecast = np.array(analysis_results['forecast'])
    

    from plots import get_time_series_buffer, get_posterior_buffer, get_residual_buffer
    
    plots_bufs = {
        'ts': get_time_series_buffer(df, forecast=forecast),
        'post': get_posterior_buffer(phi_samples),
        'resid': get_residual_buffer(np.array(stats['residuals']))
    }
    
    pdf_buf = generate_pdf_report(df, stats, plots_bufs, forecast=forecast)
    

    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"Bayesian_AR1_Report_{timestamp}.pdf"
    filepath = os.path.join(OUTPUT_DIR, filename)
    
    with open(filepath, 'wb') as f:
        f.write(pdf_buf.getvalue())
    
    return send_file(
        filepath,
        as_attachment=True,
        download_name=filename,
        mimetype='application/pdf'
    )

if __name__ == '__main__':
    app.run(debug=True)
