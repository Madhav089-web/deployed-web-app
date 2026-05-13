from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
import io
import datetime
import numpy as np

def generate_pdf_report(df, stats, plots_bufs, forecast=None):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle('Title', parent=styles['Heading1'], fontSize=28, alignment=1, spaceAfter=30, textColor=colors.HexColor("#1a73e8"))
    subtitle_style = ParagraphStyle('Subtitle', parent=styles['Normal'], fontSize=14, alignment=1, spaceAfter=50, textColor=colors.grey)
    heading_style = ParagraphStyle('Heading', parent=styles['Heading2'], fontSize=18, spaceBefore=20, spaceAfter=12, textColor=colors.HexColor("#333333"))
    content_style = ParagraphStyle('Content', parent=styles['Normal'], fontSize=11, leading=14, spaceAfter=10)
    table_header_style = ParagraphStyle('TableHeader', parent=styles['Normal'], fontSize=10, fontName='Helvetica-Bold', textColor=colors.white)
    
    elements = []
    
    elements.append(Spacer(1, 2 * inch))
    elements.append(Paragraph("Bayesian Autoregressive Analysis", title_style))
    elements.append(Paragraph("AR(1) Time Series Modeling & Forecasting Report", subtitle_style))
    elements.append(Spacer(1, 1 * inch))
    elements.append(Paragraph(f"Prepared on: {datetime.datetime.now().strftime('%B %d, %Y')}", subtitle_style))
    elements.append(PageBreak())
    
    elements.append(Paragraph("1. Dataset Overview", heading_style))
    elements.append(Paragraph("The analysis is based on the following time series data. Below is a subset of the first 10 observations:", content_style))
    
    data_subset = [["Index", "Value"]] + [[str(i), f"{v:.4f}"] for i, v in enumerate(df['value'][:10])]
    t1 = Table(data_subset, colWidths=[1*inch, 2*inch])
    t1.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#1a73e8")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ]))
    elements.append(t1)
    elements.append(Spacer(1, 0.2 * inch))
    
    elements.append(Paragraph("2. Statistical Summary", heading_style))
    stats_data = [
        ["Metric", "Value"],
        ["Total Observations", str(len(df))],
        ["Mean", f"{df['value'].mean():.4f}"],
        ["Median", f"{df['value'].median():.4f}"],
        ["Std Deviation", f"{df['value'].std():.4f}"],
        ["Minimum", f"{df['value'].min():.4f}"],
        ["Maximum", f"{df['value'].max():.4f}"]
    ]
    t2 = Table(stats_data, colWidths=[2*inch, 2*inch])
    t2.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#f1f3f4")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
    ]))
    elements.append(t2)
    
    elements.append(Paragraph("3. Model Description (AR(1))", heading_style))
    elements.append(Paragraph(
        "The Autoregressive model of order 1, AR(1), assumes that the current value y_t depends linearly on its "
        "previous value y_{t-1} plus a stochastic error term ε_t: y_t = φ * y_{t-1} + ε_t. "
        "We assume ε_t follows a Normal distribution with mean 0 and variance σ².",
        content_style
    ))
    
    elements.append(Paragraph("4. Bayesian Inference Results", heading_style))
    elements.append(Paragraph(
        "Using conjugate Normal-Inverse-Gamma priors, we derive the posterior distribution of the AR(1) coefficient (φ) "
        "and the noise variance (σ²). The results summarize our updated beliefs after observing the data.",
        content_style
    ))
    
    bayes_data = [
        ["Parameter", "Posterior Mean", "95% Credible Interval"],
        ["AR(1) Coeff (φ)", f"{stats['phi_posterior_mean']:.4f}", f"[{stats['phi_ci_lower']:.4f}, {stats['phi_ci_upper']:.4f}]"],
        ["Noise Var (σ²)", f"{stats['sigma_sq_posterior_mean']:.4f}", "N/A"]
    ]
    t3 = Table(bayes_data, colWidths=[1.5*inch, 1.5*inch, 2.5*inch])
    t3.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#e8f0fe")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ]))
    elements.append(t3)
    
    elements.append(Paragraph("5. Model Evaluation Metrics", heading_style))
    eval_data = [
        ["Metric", "Value", "Interpretation"],
        ["Log-Likelihood", f"{stats['log_lik']:.4f}", "Higher is better fit"],
        ["AIC", f"{stats['aic']:.4f}", "Lower values indicate better model selection"],
        ["BIC", f"{stats['bic']:.4f}", "Similar to AIC, penalizes complexity more"]
    ]
    t4 = Table(eval_data, colWidths=[1.5*inch, 1.5*inch, 2.5*inch])
    t4.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#fff7e6")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
    ]))
    elements.append(t4)
    elements.append(Spacer(1, 0.2 * inch))
    
    elements.append(PageBreak())
    elements.append(Paragraph("6. Visualizations", heading_style))
    
    elements.append(Paragraph("Time Series Data & Fit", styles['Heading3']))
    elements.append(Image(plots_bufs['ts'], width=6*inch, height=3*inch))
    elements.append(Spacer(1, 0.2 * inch))
    
    elements.append(Paragraph("Posterior Distribution of φ", styles['Heading3']))
    elements.append(Image(plots_bufs['post'], width=6*inch, height=3*inch))
    elements.append(Spacer(1, 0.2 * inch))
    
    elements.append(Paragraph("Residual Analysis", styles['Heading3']))
    elements.append(Image(plots_bufs['resid'], width=6*inch, height=2.5*inch))
    
    if forecast is not None:
        elements.append(PageBreak())
        elements.append(Paragraph("7. Forecast Results", heading_style))
        elements.append(Paragraph(f"Projected values for the next {len(forecast)} steps based on posterior mean of φ:", content_style))
        
        forecast_data = [["Step", "Predicted Value"]] + [[str(i+1), f"{v:.4f}"] for i, v in enumerate(forecast)]
        t5 = Table(forecast_data, colWidths=[1*inch, 2*inch])
        t5.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#dcfce7")),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ]))
        elements.append(t5)
    
    elements.append(Spacer(1, 0.5 * inch))
    elements.append(Paragraph("8. Conclusion", heading_style))
    conclusion_text = (
        f"The model estimated a φ value of {stats['phi_posterior_mean']:.4f}. "
        "The residual analysis indicates whether the model has captured all systematic variations. "
        "This report serves as a complete Bayesian diagnostic for the provided time series."
    )
    elements.append(Paragraph(conclusion_text, content_style))
    
    doc.build(elements)
    buffer.seek(0)
    return buffer
