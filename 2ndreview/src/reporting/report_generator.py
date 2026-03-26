import base64
import logging
import os
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pdfkit
from jinja2 import Environment, FileSystemLoader

logger = logging.getLogger(__name__)

# Human-readable labels for each violation type
VIOLATION_LABELS = {
    'FACE_DISAPPEARED':  'Face Not Visible',
    'MULTIPLE_FACES':    'Multiple People Detected',
    'GAZE_AWAY':         'Looking Away from Screen',
    'VOICE_DETECTED':    'Voice / Noise Detected',
    'OBJECT_DETECTED':   'Forbidden Object Detected',
    'MOUTH_MOVING':      'Mouth Movement Detected',
    'AUDIO_DETECTED':    'Audio Activity Detected',
}

# Severity level → CSS colour token used in the template
SEVERITY_COLOURS = {1: '#10b981', 2: '#f59e0b', 3: '#f97316', 4: '#ef4444', 5: '#7c3aed'}
SEVERITY_LABELS  = {1: 'Low', 2: 'Moderate', 3: 'Medium', 4: 'High', 5: 'Critical'}

# Verdict thresholds (based on total violations)
def _verdict(total, terminated):
    if terminated:
        return ('TERMINATED', '#ef4444')
    if total == 0:
        return ('CLEARED', '#10b981')
    if total <= 2:
        return ('MINOR CONCERN', '#f59e0b')
    return ('FLAGGED', '#f97316')


class ReportGenerator:
    def __init__(self, config):
        self.config = config.get('reporting', {})
        self.output_dir = self.config.get('output_dir', './reports/generated')
        self.image_dir  = os.path.join(self.output_dir, 'images')
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.image_dir,  exist_ok=True)

        base_dir      = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        template_path = os.path.join(base_dir, 'templates')
        self.template_env = Environment(loader=FileSystemLoader(template_path))

        # Severity mapping from config (with sensible defaults)
        self.severity_map = self.config.get('severity_levels', {
            'FACE_DISAPPEARED': 1,
            'GAZE_AWAY':        2,
            'VOICE_DETECTED':   3,
            'MULTIPLE_FACES':   4,
            'OBJECT_DETECTED':  5,
            'AUDIO_DETECTED':   3,
        })

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_report(self, student_info, violations, output_format='pdf'):
        try:
            terminated = any(
                v['type'] in ('FACE_DISAPPEARED', 'MULTIPLE_FACES', 'OBJECT_DETECTED',
                               'GAZE_AWAY', 'VOICE_DETECTED')
                for v in violations
            )
            verdict_label, verdict_colour = _verdict(len(violations), len(violations) >= 5)

            # Enrich each violation with display-friendly fields
            enriched = []
            for v in violations:
                sev   = self.severity_map.get(v['type'], 1)
                enriched.append({
                    **v,
                    'label':           VIOLATION_LABELS.get(v['type'], v['type'].replace('_', ' ').title()),
                    'time_display':    self._fmt_ts(v['timestamp']),
                    'severity':        sev,
                    'severity_label':  SEVERITY_LABELS.get(sev, 'Unknown'),
                    'severity_colour': SEVERITY_COLOURS.get(sev, '#6b7280'),
                })

            report_data = {
                'student':         student_info,
                'violations':      enriched,
                'generated_at':    datetime.now().strftime('%d %B %Y, %H:%M'),
                'stats':           self._calculate_stats(violations),
                'verdict_label':   verdict_label,
                'verdict_colour':  verdict_colour,
                'timeline_uri':    self._chart_uri(self._generate_timeline(violations, student_info['id'])),
                'heatmap_uri':     self._chart_uri(self._generate_heatmap(violations,  student_info['id'])),
                'violation_labels': VIOLATION_LABELS,
                'severity_colours': SEVERITY_COLOURS,
                'severity_labels':  SEVERITY_LABELS,
            }

            template     = self.template_env.get_template('base_report.html')
            html_content = template.render(report_data)

            timestamp   = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename    = f"report_{student_info['id']}_{timestamp}"
            output_path = os.path.join(self.output_dir, f'{filename}.{output_format.lower()}')

            if output_format.lower() == 'pdf':
                try:
                    options = {
                        'enable-local-file-access': None,
                        'quiet': '',
                        'margin-top': '10mm', 'margin-right': '10mm',
                        'margin-bottom': '10mm', 'margin-left': '10mm',
                    }
                    wk_path   = self.config.get('wkhtmltopdf_path')
                    pdf_cfg   = pdfkit.configuration(wkhtmltopdf=wk_path) if wk_path else None
                    pdfkit.from_string(html_content, output_path,
                                       options=options, configuration=pdf_cfg)
                except Exception as pdf_err:
                    logger.warning('PDF generation failed (%s). Falling back to HTML.', pdf_err)
                    output_path = os.path.join(self.output_dir, f'{filename}.html')
                    with open(output_path, 'w', encoding='utf-8') as f:
                        f.write(html_content)
            else:
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write(html_content)

            logger.info('Report generated: %s', output_path)
            return output_path

        except Exception as e:
            logger.error('Failed to generate report: %s', e, exc_info=True)
            return None

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def _calculate_stats(self, violations):
        stats = {'total': len(violations), 'by_type': {}, 'severity_score': 0,
                 'average_severity': 0}
        for v in violations:
            stats['by_type'][v['type']] = stats['by_type'].get(v['type'], 0) + 1
            stats['severity_score'] += self.severity_map.get(v['type'], 1)
        if stats['total']:
            stats['average_severity'] = round(stats['severity_score'] / stats['total'], 1)
        return stats

    # ------------------------------------------------------------------
    # Charts
    # ------------------------------------------------------------------

    def _generate_timeline(self, violations, student_id):
        if not violations:
            return None
        try:
            times, sevs, labels, colours = [], [], [], []
            for v in violations:
                t = self._parse_ts(v['timestamp'])
                if t is None:
                    continue
                sev = self.severity_map.get(v['type'], 1)
                times.append(t)
                sevs.append(sev)
                labels.append(VIOLATION_LABELS.get(v['type'], v['type']))
                colours.append(SEVERITY_COLOURS.get(sev, '#6b7280'))

            if not times:
                return None

            fig, ax = plt.subplots(figsize=(13, 4))
            fig.patch.set_facecolor('#f8fafc')
            ax.set_facecolor('#f8fafc')

            # Vertical drop lines
            for t, s, c in zip(times, sevs, colours):
                ax.plot([t, t], [0, s], color=c, linewidth=1.2, alpha=0.4, zorder=1)

            # Scatter points
            for sev_level, colour in SEVERITY_COLOURS.items():
                mask = [i for i, s in enumerate(sevs) if s == sev_level]
                if mask:
                    ax.scatter([times[i] for i in mask], [sevs[i] for i in mask],
                               color=colour, s=100, zorder=3,
                               label=f'{SEVERITY_LABELS[sev_level]} (sev {sev_level})')

            # Annotation labels
            for t, s, lbl, c in zip(times, sevs, labels, colours):
                ax.annotate(lbl, (t, s), textcoords='offset points',
                            xytext=(0, 10), ha='center', fontsize=7.5,
                            color=c, fontweight='bold')

            ax.set_yticks(range(1, 6))
            ax.set_yticklabels([f'{SEVERITY_LABELS[i]} ({i})' for i in range(1, 6)], fontsize=8)
            ax.set_ylim(0, 6.5)
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=8)
            ax.set_xlabel('Time', fontsize=9)
            ax.set_ylabel('Severity', fontsize=9)
            ax.set_title('Violation Timeline', fontsize=12, fontweight='bold', pad=12)
            ax.grid(True, axis='y', linestyle='--', alpha=0.4)
            ax.spines[['top', 'right']].set_visible(False)
            ax.legend(fontsize=7.5, loc='upper right', framealpha=0.7)
            plt.tight_layout()

            path = os.path.join(self.image_dir, f'timeline_{student_id}.png')
            plt.savefig(path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
            plt.close()
            return path
        except Exception as e:
            logger.error('Timeline chart failed: %s', e)
            return None

    def _generate_heatmap(self, violations, student_id):
        if not violations:
            return None
        try:
            counts = {}
            for v in violations:
                counts[v['type']] = counts.get(v['type'], 0) + 1

            sorted_items = sorted(counts.items(), key=lambda x: x[1], reverse=True)
            raw_types, raw_counts = zip(*sorted_items)

            # Use human-readable labels on the chart
            display_labels = [VIOLATION_LABELS.get(t, t.replace('_', ' ').title()) for t in raw_types]
            bar_colours    = [SEVERITY_COLOURS.get(self.severity_map.get(t, 1), '#6b7280') for t in raw_types]

            fig, ax = plt.subplots(figsize=(10, max(3, len(raw_types) * 0.9)))
            fig.patch.set_facecolor('#f8fafc')
            ax.set_facecolor('#f8fafc')

            bars = ax.barh(display_labels, raw_counts, color=bar_colours,
                           edgecolor='white', linewidth=1.2, height=0.55)

            for bar, cnt in zip(bars, raw_counts):
                ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                        str(int(cnt)), va='center', ha='left', fontsize=10, fontweight='bold')

            ax.set_xlabel('Number of Occurrences', fontsize=9)
            ax.set_title('Violation Frequency Breakdown', fontsize=12, fontweight='bold', pad=12)
            ax.set_xlim(0, max(raw_counts) * 1.25)
            ax.grid(True, axis='x', linestyle='--', alpha=0.4)
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.tick_params(axis='y', labelsize=9)
            plt.tight_layout()

            path = os.path.join(self.image_dir, f'heatmap_{student_id}.png')
            plt.savefig(path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
            plt.close()
            return path
        except Exception as e:
            logger.error('Frequency chart failed: %s', e)
            return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_ts(ts_str):
        """Parse a timestamp string into a datetime, trying multiple formats."""
        for fmt in ('%Y%m%d_%H%M%S_%f', '%Y-%m-%dT%H:%M:%S.%f', '%Y-%m-%d %H:%M:%S'):
            try:
                return datetime.strptime(ts_str, fmt)
            except ValueError:
                continue
        return None

    @staticmethod
    def _fmt_ts(ts_str):
        """Return a human-readable timestamp string for display."""
        dt = ReportGenerator._parse_ts(ts_str)
        return dt.strftime('%d %b %Y  %H:%M:%S') if dt else ts_str

    @staticmethod
    def _chart_uri(image_path):
        """Convert a PNG file to a base64 data URI so the HTML is self-contained."""
        if not image_path or not os.path.exists(image_path):
            return None
        with open(image_path, 'rb') as f:
            encoded = base64.b64encode(f.read()).decode('utf-8')
        return f'data:image/png;base64,{encoded}'
