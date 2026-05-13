document.addEventListener('DOMContentLoaded', function() {
    const downloadBtn = document.getElementById('downloadBtn');
    if (downloadBtn) {
        downloadBtn.addEventListener('click', function(e) {
            const btn = e.currentTarget;
            
            const originalText = btn.innerHTML;
            btn.innerHTML = `
                <span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>
                Generating Report...
            `;
            btn.style.pointerEvents = 'none';
            btn.style.opacity = '0.7';
            
            setTimeout(() => {
                btn.innerHTML = originalText;
                btn.classList.remove('disabled');
                
                const alertContainer = document.getElementById('alertContainer');
                if (alertContainer) {
                    const alert = document.createElement('div');
                    alert.className = 'alert alert-success bg-dark border-success text-white mt-3 fade show';
                    alert.innerHTML = 'Report generation successful! Check your downloads.';
                    alertContainer.appendChild(alert);
                    
                    setTimeout(() => {
                        alert.classList.remove('show');
                        setTimeout(() => alert.remove(), 500);
                    }, 5000);
                }
            }, 3000);
        });
    }
});
