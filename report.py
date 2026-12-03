from io import BytesIO
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4

def make_pdf(a, profile, labels, coverage, neighbor, gain):
    buf=BytesIO(); styles=getSampleStyleSheet(); styles['Title'].textColor=colors.HexColor('#722F37')
    doc=SimpleDocTemplate(buf,pagesize=A4,rightMargin=42,leftMargin=42,topMargin=36,bottomMargin=36)
    story=[Paragraph('WINE INTELLIGENCE 3.0',styles['Title']),Paragraph('Chemical profile assessment | Educational research prototype',styles['Normal']),Spacer(1,16)]
    def para(s): story.append(Paragraph(s,styles['Normal']));story.append(Spacer(1,8))
    para(f'<b>Predicted quality: {a["prediction"]:.2f}/10</b> | 90% target interval: {a["lower"]:.2f} - {a["upper"]:.2f}')
    para(f'Observed held-out coverage: {coverage:.1%}. This is marginal coverage, not an individual probability.')
    para(f'Reference distance: {a["distance"]:.2f}. '+('Unusual profile: prediction and interval may be unreliable.' if a['unusual'] else 'Not flagged as unusual; accuracy is not guaranteed.'))
    para(f'Mean observed rating of five nearest training profiles: {neighbor:.2f}.')
    para('Default search: '+('Blocked for unusual input.' if a['unusual'] else 'No qualifying alternative.' if gain is None else f'Best candidate predicted gain {gain:+.2f}; not a causal effect.'))
    rows=[['Chemical property','Input value']]+[[labels[f],f'{v:.5g}'] for f,v in profile.items()]
    t=Table(rows,colWidths=[300,170]);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#722F37')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#F8F4EF'),colors.white]),('BOTTOMPADDING',(0,0),(-1,-1),6)]));story.extend([t,Spacer(1,14)])
    para('Limitations: observational model outputs are not causal or production instructions. Expert ratings are subjective. Dataset: Kaggle Wine Quality (yasserh).')
    doc.build(story);return buf.getvalue()
