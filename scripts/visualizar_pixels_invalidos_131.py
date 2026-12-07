"""Figura de diagnóstico dos pixels RedEdge=0 da parcela 131 em R5."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from milho_experiment.indices import rrenir_indices

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/analysis/auditoria_parcela131'


def main():
    a = np.load(ROOT / 'artifacts/archive/legacy/pipeline/stage4_2324/npy/R5__p131_d50_b4.npy')
    idx = rrenir_indices(a)
    veg = idx['NDVI'] > .3
    bad = veg & (a[..., 1] == 0)
    good = veg & (a[..., 1] > 0)
    yy, xx = np.where(bad)
    assert len(yy) == 5
    before = float(idx['CIrededge'][veg].mean())
    after = float(idx['CIrededge'][good].mean())
    share = float(idx['CIrededge'][bad].sum() / idx['CIrededge'][veg].sum())
    x0, x1 = int(xx.min()) - 8, int(xx.max()) + 9
    y0, y1 = int(yy.min()) - 8, int(yy.max()) + 9
    rgb = a[..., [2, 0, 1]]
    lo, hi = np.percentile(rgb[veg], [2, 98], axis=0)
    rgb = np.clip((rgb - lo) / (hi - lo + 1e-8), 0, 1)
    plt.rcParams.update({'font.size': 11, 'axes.titlesize': 12})
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    fig.subplots_adjust(top=.88, bottom=.20, hspace=.48, wspace=.35)
    fig.suptitle('Parcela 131 · bloco 4 · Dose_N = 50 · R5', fontsize=19, fontweight='bold', y=.975)
    fig.text(.5, .929, 'Cinco pixels com RedEdge zero distorcem a média de CIrededge',
             ha='center', fontsize=13)
    ax = axes[0, 0]
    ax.imshow(rgb, interpolation='nearest')
    ax.add_patch(Rectangle((x0-.5, y0-.5), x1-x0, y1-y0, fill=False, ec='#ffff00', lw=2))
    ax.annotate('Região ampliada em B e C', xy=(x1, (y0+y1)/2), xytext=(85, 45),
                color='white', fontsize=10, arrowprops=dict(arrowstyle='->', color='yellow'),
                bbox=dict(facecolor='black', alpha=.7, edgecolor='none', pad=4))
    ax.set_title('A · Localização no recorte de 256 × 256 pixels', loc='left', pad=10)
    ax.set_xlabel('Coluna do recorte'); ax.set_ylabel('Linha do recorte')

    def zoom(ax):
        ax.set_xlim(x0-.5, x1-.5); ax.set_ylim(y1-.5, y0-.5)
        ax.set_xlabel('Coluna do recorte'); ax.set_ylabel('Linha do recorte')
        for y, x in zip(yy, xx):
            ax.add_patch(Rectangle((x-.5, y-.5), 1, 1, fill=False, ec='#ff3c39', lw=2))

    ax = axes[0, 1]
    im = ax.imshow(a[..., 1], cmap='gray', vmin=0, vmax=np.percentile(a[..., 1][veg], 98),
                   interpolation='nearest')
    zoom(ax)
    ax.set_title('B · Banda RedEdge: cinco pixels com valor zero', loc='left', pad=10)
    fig.colorbar(im, ax=ax, fraction=.046, pad=.03, label='Banda normalizada')
    ax.text(.98, .04, 'Contornos vermelhos: pixels inválidos\nque passam no filtro de vegetação',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=9, color='white',
            bbox=dict(facecolor='black', alpha=.8, edgecolor='none', pad=4))

    ax = axes[1, 0]
    ci = np.ma.masked_where(~veg | (idx['CIrededge'] <= 0), idx['CIrededge'])
    im = ax.imshow(ci, cmap='viridis', norm=LogNorm(vmin=.01, vmax=float(ci.max())),
                   interpolation='nearest')
    zoom(ax)
    ax.set_title('C · CIrededge: valores extremos nos mesmos pixels', loc='left', pad=10)
    fig.colorbar(im, ax=ax, fraction=.046, pad=.03, label='CIrededge · escala logarítmica')
    ax.text(.98, .04, 'Máximo: 2,13 milhões', transform=ax.transAxes, ha='right', va='bottom',
            fontsize=10, color='white', bbox=dict(facecolor='black', alpha=.8, edgecolor='none', pad=4))

    ax = axes[1, 1]
    bars = ax.bar([0, 1], [before, after], color=['#d95b52', '#258675'], width=.55)
    ax.set_xticks([0, 1], ['Média original', 'Média sem os\n5 pixels inválidos'])
    ax.set_ylim(0, 110); ax.set_ylabel('CIrededge médio da parcela')
    ax.set_title('D · Efeito na média do índice', loc='left', pad=10)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    for bar, value in zip(bars, [before, after]):
        ax.text(bar.get_x()+bar.get_width()/2, value+1.5,
                f'{value:.3f}'.replace('.', ','), ha='center', va='bottom', fontweight='bold', fontsize=14)
    ax.text(.5, .96, f'5 de {veg.sum():,} pixels selecionados\nrespondem por {share*100:.2f}% da soma do índice'
            .replace(',', '.').replace('99.33', '99,33'), transform=ax.transAxes,
            ha='center', va='top', fontsize=10)
    fig.text(.07, .035,
             'CIrededge = NIR / (RedEdge + 10⁻⁸) − 1. O filtro NDVI não verifica a validade de RedEdge.\n'
             'Os cinco pixels já têm RedEdge zero na imagem de origem e ficam dentro do polígono da parcela.\n'
             'A exclusão se aplica à média deste índice; a parcela e a imagem são preservadas.\n'
             'Branco em C: pixels fora do filtro NDVI ou com CIrededge ≤ 0, omitidos da escala logarítmica.',
             fontsize=10, linespacing=1.5)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf', 'svg'):
        path = OUT / f'parcela131_pixels_invalidos.{ext}'
        fig.savefig(path, dpi=180, facecolor='white', bbox_inches='tight')
        print(path)
    plt.close(fig)


if __name__ == '__main__':
    main()
