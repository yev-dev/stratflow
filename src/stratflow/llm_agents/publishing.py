"""Opt-in output renderer; creates real documents/charts, never sends email."""
from __future__ import annotations
from datetime import UTC, datetime
from email.message import EmailMessage
from html import escape
from pathlib import Path
from uuid import uuid4
from io import BytesIO
from typing import Any
from stratflow.db.base import DBStore
from stratflow.utils.paths import resolve_app_paths


def publish_agent_answer(store: DBStore, *, run_id: str, agent_id: str,
                         title: str, answer: str, kind: str,
                         recipient: str | None = None) -> str:
    """Publish a structured answer and existing chart artifact references.

    Email is only a draft (.eml), not an external-send side effect.
    """
    valid = {'markdown': 'md', 'html': 'html', 'docx': 'docx',
             'pdf': 'pdf', 'email_draft': 'eml'}
    if kind not in valid:
        raise ValueError(f'Unsupported artifact kind: {kind}')
    base = resolve_app_paths(create=True).reports / 'agents' / run_id
    base.mkdir(parents=True,exist_ok=True)
    filename = f'report_{uuid4().hex[:10]}.{valid[kind]}'
    output = base / filename
    charts = [row for row in store.list_agent_artifacts(run_id)
              if row['kind'] == 'chart' and Path(row['file_path']).is_file()]
    citations = []
    for event in store.list_agent_events(run_id):
        citations.extend(event['details'].get('citations', []))
    citations = list(dict.fromkeys(citations))[:50]
    if kind == 'markdown':
        content = f'# {title}\n\n{answer}\n\n'
        content += '\n'.join(f'- Source: {cite}' for cite in citations)
        content += '\n\n' + '\n'.join(f'![Chart]({Path(c["file_path"]).name})' for c in charts)
        output.write_text(content,encoding='utf-8')
    elif kind == 'html':
        content = f'<h1>{escape(title)}</h1><p>{escape(answer).replace(chr(10), "<br>")}</p>'
        content += '<h2>References</h2><ul>' + ''.join(f'<li>{escape(c)}</li>' for c in citations) + '</ul>'
        content += ''.join(f'<p>Chart: {escape(c["file_path"])}</p>' for c in charts)
        output.write_text('<!doctype html><html><meta charset="utf-8"><body>'+content+'</body></html>',encoding='utf-8')
    elif kind == 'email_draft':
        message = EmailMessage()
        message['Subject'] = title[:150]
        if recipient:
            # A draft only: caller explicitly chooses recipient when sending elsewhere.
            if '\n' in recipient or '\r' in recipient or '@' not in recipient:
                raise ValueError('Invalid draft recipient')
            message['To'] = recipient
        message.set_content(answer + '\n\nReferences:\n' + '\n'.join(citations))
        output.write_bytes(message.as_bytes())
    elif kind == 'docx':
        from docx import Document
        from docx.shared import Inches
        doc = Document()
        doc.add_heading(title,0)
        doc.add_paragraph('Generated (UTC): ' + datetime.now(UTC).isoformat())
        for paragraph in answer.split('\n'):
            if paragraph.strip(): doc.add_paragraph(paragraph)
        for chart in charts:
            doc.add_picture(chart['file_path'],width=Inches(6.0))
        if citations:
            doc.add_heading('Sources',level=1)
            for cite in citations: doc.add_paragraph(cite,style='List Bullet')
        doc.save(str(output))
    else:  # pdf
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
        from reportlab.lib import colors
        stylesheet=getSampleStyleSheet()
        story=[Paragraph(escape(title),stylesheet['Title']),Spacer(1,14)]
        for paragraph in answer.split('\n'):
            if paragraph.strip():
                story.append(Paragraph(escape(paragraph),stylesheet['BodyText']))
                story.append(Spacer(1,8))
        for chart in charts:
            image = Image(chart['file_path'])
            w,h=image.imageWidth,image.imageHeight
            ratio = min(470/max(w,1), 340/max(h,1))
            image.drawWidth=w*ratio;image.drawHeight=h*ratio
            story.append(image);story.append(Spacer(1,12))
        if citations:
            story.append(Paragraph('Sources',stylesheet['Heading2']))
            for cite in citations:story.append(Paragraph(escape(cite),stylesheet['BodyText']))
        SimpleDocTemplate(str(output),pagesize=(595,842)).build(story)
    artifact_id=uuid4().hex
    store.add_agent_artifact(artifact_id,run_id,agent_id,kind,str(output),
                             {'title':title[:200],'citations':len(citations)})
    return artifact_id
