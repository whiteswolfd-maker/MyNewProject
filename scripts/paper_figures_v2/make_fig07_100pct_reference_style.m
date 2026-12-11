function make_fig07_100pct_reference_style(edgeMode)
% Figure 7 style sample following the supplied reference paper's visual grammar.
if nargin < 1
    edgeMode = 'raw';
end
if islogical(edgeMode) || isnumeric(edgeMode)
    if edgeMode
        edgeMode = 'global';
    else
        edgeMode = 'raw';
    end
end

scriptDir = fileparts(mfilename('fullpath'));
root = fileparts(fileparts(scriptDir));
sourceDir = fullfile(root, 'outputs', 'paper_figures_style_samples', ...
    'fig07_100pct_reference_style');
if strcmp(edgeMode, 'global')
    outDir = fullfile(root, 'outputs', 'paper_figures_style_samples', ...
        'fig07_100pct_reference_style_cleanedge');
    outputStem = 'fig07_100pct_reference_style_cleanedge';
elseif strcmp(edgeMode, 'local')
    outDir = fullfile(root, 'outputs', 'paper_figures_style_samples', ...
        'fig07_100pct_reference_style_localrepair');
    outputStem = 'fig07_100pct_reference_style_localrepair';
elseif strcmp(edgeMode, 'ale') || strcmp(edgeMode, 'stair')
    outDir = fullfile(root, 'outputs', 'paper_figures_style_samples', ...
        'fig07_100pct_reference_style_alestep');
    outputStem = 'fig07_100pct_reference_style_alestep';
else
    outDir = sourceDir;
    outputStem = 'fig07_100pct_reference_style';
end
dataPath = fullfile(sourceDir, 'data', ...
    'fig07_100pct_reference_style_data.mat');

if ~isfile(dataPath)
    error('Missing prepared data: %s', dataPath);
end
if ~isfolder(outDir)
    mkdir(outDir);
end
S = load(dataPath);

timesUs = double(S.times_s(:)) * 1e6;
radiusMm = double(S.r_m(:)) * 1000;
fieldNames = {'rho', 'u', 'p'};
rowLabels = {'(a)  密度 \rho', '(b)  速度 u', '(c)  压力 p'};
fieldUnits = {'\rho  (kg m^{-3})', 'u  (m s^{-1})', 'p  (MPa)'};
columns = {'ALE 参考', '普通网络', ...
    '无 PDE 约束模型', '完整 PINN'};
modes = {'ref', 'data_only', 'no_pde', 'full'};
metrics = jsondecode(char(S.metrics_json));

fig = figure( ...
    'Visible', 'off', ...
    'Color', 'w', ...
    'Units', 'inches', ...
    'Position', [1 1 13.6 8.2], ...
    'PaperUnits', 'inches', ...
    'PaperPosition', [0 0 13.6 8.2], ...
    'PaperSize', [13.6 8.2]);

left = 0.145;
panelWidth = 0.170;
hGap = 0.018;
panelHeight = 0.220;
rowBottom = [0.690, 0.390, 0.090];

layoutAx = axes(fig, 'Position', [0 0 1 1], 'Visible', 'off');
for col = 1:numel(columns)
    x0 = left + (col - 1) * (panelWidth + hGap);
    text(layoutAx, x0 + panelWidth / 2, 0.945, columns{col}, ...
        'Units', 'normalized', ...
        'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'bottom', ...
        'FontSize', 10.5, ...
        'FontWeight', 'normal', ...
        'Color', [0.12 0.12 0.12]);
end

for row = 1:3
    field = fieldNames{row};
    climit = double(S.field_scales(row, :));
    dataMax = double(S.field_maxima(row));
    y0 = rowBottom(row);
    if strcmp(edgeMode, 'ale') || strcmp(edgeMode, 'stair')
        referenceValues = double(S.(['ref_' field]));
        commonLeftEdge = first_finite_index(referenceValues);
    end

    text(layoutAx, 0.100, y0 + panelHeight / 2, rowLabels{row}, ...
        'Units', 'normalized', ...
        'HorizontalAlignment', 'right', ...
        'VerticalAlignment', 'middle', ...
        'FontSize', 10.5, ...
        'Color', [0.12 0.12 0.12]);

    for col = 1:numel(columns)
        x0 = left + (col - 1) * (panelWidth + hGap);
        ax = axes(fig, 'Position', [x0, y0, panelWidth, panelHeight]);

        key = modes{col};
        values = double(S.([key '_' field]));
        if strcmp(field, 'p')
            values = values / 1e6;
        end
        if strcmp(edgeMode, 'global')
            values = monotone_left_display_mask(values);
        elseif strcmp(edgeMode, 'local')
            values = local_left_display_repair(values);
        elseif strcmp(edgeMode, 'ale') || strcmp(edgeMode, 'stair')
            % Use the monotone ALE grid boundary as a common display crop.
            % Fill only display-mask gaps so every row reaches that boundary.
            % Field values inside the crop and all reported metrics stay raw.
            values = common_left_display_mask(values, commonLeftEdge);
        end

        imageHandle = imagesc(ax, radiusMm, timesUs, values);
        set(imageHandle, 'AlphaData', ~isnan(values), ...
            'AlphaDataMapping', 'none');
        axis(ax, 'xy');
        set(ax, ...
            'Color', 'w', ...
            'Box', 'on', ...
            'LineWidth', 0.6, ...
            'TickDir', 'out', ...
            'FontSize', 8.0, ...
            'XColor', [0.38 0.38 0.38], ...
            'YColor', [0.38 0.38 0.38], ...
            'Layer', 'top');
        xlim(ax, [radiusMm(1), radiusMm(end)]);
        ylim(ax, [timesUs(1), timesUs(end)]);
        xticks(ax, 200:200:1200);
        yticks(ax, 200:200:800);
        colormap(ax, turbo(256));
        caxis(ax, climit);

        if row < 3
            set(ax, 'XTickLabel', []);
        else
            xlabel(ax, '位置 r (mm)', 'FontSize', 9.5);
        end
        if col > 1
            set(ax, 'YTickLabel', []);
        else
            ylabel(ax, '时间 t (\mus)', 'FontSize', 9.5);
        end

        if col > 1
            metric = metrics.(key).(field);
            text(layoutAx, x0 + panelWidth / 2, ...
                y0 + panelHeight + 0.007, ...
                sprintf('L_2 %.2f%%   覆盖 %.2f%%', ...
                    metric.relative_l2_pct, ...
                    100 * metric.coverage_fraction), ...
                'Units', 'normalized', ...
                'HorizontalAlignment', 'center', ...
                'VerticalAlignment', 'bottom', ...
                'FontSize', 7.3, ...
                'Color', [0.30 0.30 0.30]);
        end
    end

    cbarX = left + 4 * panelWidth + 3 * hGap + 0.018;
    cbar = colorbar(ax);
    cbar.Position = [cbarX, y0 + 0.006, 0.012, panelHeight - 0.012];
    cbar.FontSize = 7.5;
    cbar.Color = [0.38 0.38 0.38];
    cbar.Label.String = fieldUnits{row};
    cbar.Label.Interpreter = 'tex';
    cbar.Label.FontSize = 8.5;
    cbar.Label.Color = [0.20 0.20 0.20];

    if dataMax > climit(2) * (1 + 1e-12)
        text(layoutAx, cbarX + 0.006, y0 - 0.005, ...
            sprintf('max %.3g', dataMax), ...
            'Units', 'normalized', ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'top', ...
            'FontSize', 6.8, ...
            'Color', [0.48 0.48 0.48]);
    end
end

set(findall(fig, '-property', 'FontName'), ...
    'FontName', 'Microsoft YaHei');

savefig(fig, fullfile(outDir, [outputStem '.fig']));
exportgraphics(fig, ...
    fullfile(outDir, [outputStem '.pdf']), ...
    'ContentType', 'vector', 'BackgroundColor', 'white');
exportgraphics(fig, ...
    fullfile(outDir, [outputStem '.png']), ...
    'Resolution', 300, 'BackgroundColor', 'white');
print(fig, ...
    fullfile(outDir, [outputStem '.svg']), '-dsvg');
close(fig);

fprintf('Wrote figure 7 reference-style sample in %s\n', outDir);
end

function firstValid = first_finite_index(values)
firstValid = zeros(size(values, 1), 1);
for row = 1:size(values, 1)
    valid = find(isfinite(values(row, :)), 1, 'first');
    if isempty(valid)
        firstValid(row) = size(values, 2) + 1;
    else
        firstValid(row) = valid;
    end
end
end

function values = common_left_display_mask(values, commonLeftEdge)
% Crop to the common monotone ALE boundary and bridge display-mask gaps.
% A short gap is filled from the nearest valid model cell on that row.
% This is a display-only operation: the prepared field array is unchanged.
for row = 1:size(values, 1)
    boundary = commonLeftEdge(row);
    if boundary < 1 || boundary > size(values, 2)
        continue;
    end
    firstValid = find(isfinite(values(row, :)), 1, 'first');
    if isempty(firstValid)
        values(row, :) = NaN;
        continue;
    end
    if firstValid > boundary
        values(row, boundary:firstValid - 1) = values(row, firstValid);
    end
    if boundary > 1
        values(row, 1:boundary - 1) = NaN;
    end
end
end

function values = monotone_left_display_mask(values)
% Remove inward display-edge retreats without changing the stored data.
firstValid = first_finite_index(values);
firstValid = cummax(firstValid);
for row = 1:size(values, 1)
    if firstValid(row) > 1 && firstValid(row) <= size(values, 2)
        values(row, 1:firstValid(row) - 1) = NaN;
    end
end
end

function values = local_left_display_repair(values)
% Repair only deep inward excursions; retain ordinary quantized steps.
firstValid = first_finite_index(values);
corrected = firstValid;
row = 2;
while row <= size(values, 1)
    if firstValid(row) > firstValid(row - 1) - 2
        row = row + 1;
        continue;
    end

    left = row - 1;
    recoveryValue = firstValid(left) - 1;
    searchEnd = min(size(values, 1), row + 20);
    right = find(firstValid(row:searchEnd) >= recoveryValue, 1, 'first');
    if isempty(right)
        row = row + 1;
        continue;
    end
    right = row + right - 1;
    corrected(left:right) = round(linspace( ...
        firstValid(left), firstValid(right), right - left + 1));
    row = right + 1;
end
for row = 1:size(values, 1)
    if corrected(row) > 1 && corrected(row) <= size(values, 2)
        values(row, 1:corrected(row) - 1) = NaN;
    end
end
end
