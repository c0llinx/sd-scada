# Copyright 2024 SD-SCADA Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""IEEE-compliant publication plot style."""
import matplotlib.pyplot as plt
import matplotlib as mpl
import cycler

SINGLE_COL_WIDTH = 3.5   # inches
DOUBLE_COL_WIDTH = 7.16
FONT_SIZE = 9
FONT_FAMILY = 'serif'

# Colorblind-safe 8-color palette
COLORS = [
    '#0072B2',  # Blue (Proposed)
    '#D55E00',  # Vermillion
    '#009E73',  # Bluish Green
    '#CC79A7',  # Reddish Purple
    '#F0E442',  # Yellow
    '#56B4E9',  # Sky Blue
    '#E69F00',  # Orange
    '#000000',  # Black
]

MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
LINESTYLES = ['-', '--', '-.', ':', '-', '--', '-.', ':']

ALGORITHM_STYLE = {
    'SD-SCADA (Proposed)': {'color': COLORS[0], 'marker': 'o', 'ls': '-',  'lw': 2.0, 'zorder': 10},
    'EDF Global':          {'color': COLORS[1], 'marker': 's', 'ls': '--', 'lw': 1.5},
    'Least Loaded':        {'color': COLORS[2], 'marker': '^', 'ls': '-.', 'lw': 1.5},
    'K8s HPA':             {'color': COLORS[3], 'marker': 'D', 'ls': ':',  'lw': 1.5},
    'DQN Scheduler':       {'color': COLORS[4], 'marker': 'v', 'ls': '-',  'lw': 1.5},
    'Round Robin':         {'color': COLORS[5], 'marker': 'P', 'ls': '--', 'lw': 1.2},
    'Static Partition':    {'color': COLORS[6], 'marker': 'X', 'ls': '-.', 'lw': 1.2},
    'Traditional SCADA':   {'color': COLORS[7], 'marker': '*', 'ls': ':',  'lw': 1.2},
}

def apply_ieee_style():
    """Apply IEEE-compliant matplotlib style globally."""
    plt.rcParams.update({
        'font.family': FONT_FAMILY,
        'font.size': FONT_SIZE,
        'axes.labelsize': FONT_SIZE,
        'axes.titlesize': FONT_SIZE + 1,
        'xtick.labelsize': FONT_SIZE - 1,
        'ytick.labelsize': FONT_SIZE - 1,
        'legend.fontsize': FONT_SIZE - 1,
        'figure.figsize': (SINGLE_COL_WIDTH, 2.5),
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.format': 'pdf',
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.02,
        'axes.linewidth': 0.6,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linewidth': 0.5,
        'grid.linestyle': '--',
        'lines.linewidth': 1.5,
        'lines.markersize': 5,
        'axes.prop_cycle': cycler.cycler(color=COLORS),
        'legend.framealpha': 0.8,
        'legend.edgecolor': '0.8',
    })

def create_figure(width='single', height_ratio=0.7, nrows=1, ncols=1):
    """Create figure with IEEE dimensions."""
    w = SINGLE_COL_WIDTH if width == 'single' else DOUBLE_COL_WIDTH
    h = w * height_ratio / ncols * nrows
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h))
    return fig, axes

def save_figure(fig, name, output_dir='output/figures'):
    """Save figure as PDF + PNG."""
    import os
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(f'{output_dir}/{name}.pdf')
    fig.savefig(f'{output_dir}/{name}.png', dpi=300)
    print(f'Saved: {output_dir}/{name}.pdf and .png')
