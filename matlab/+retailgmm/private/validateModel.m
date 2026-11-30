function model = validateModel(model, nFeatures)
%VALIDATEMODEL Check parameter shapes before scoring or initializing.

if ~all(isfield(model, ["CovarianceType", "Weights", "Means", "Covariances"]))
    error("retailgmm:InvalidModel", "The mixture model is missing required parameters.");
end
type = string(model.CovarianceType);
if ~isscalar(type) || ~ismember(type, ["full", "tied", "diag", "spherical"])
    error("retailgmm:InvalidModel", "Unrecognized covariance type.");
end
[nComponents, modelFeatures] = size(model.Means);
if nComponents < 1 || modelFeatures ~= nFeatures || ~ismatrix(model.Means)
    error("retailgmm:InvalidModel", "The model feature count must match the columns of X.");
end
validateattributes(model.Means, "numeric", ["real", "finite"]);
validateattributes(model.Weights, "numeric", ...
    {'vector', 'numel', nComponents, 'real', 'finite', 'nonnegative'});
weights = double(model.Weights(:));
if abs(sum(weights) - 1) > 1e-8
    error("retailgmm:InvalidModel", "Mixture weights must sum to one.");
end

covariances = model.Covariances;
validateattributes(covariances, "numeric", ["real", "finite"]);
switch type
    case "full"
        validShape = size(covariances, 1) == nFeatures && ...
            size(covariances, 2) == nFeatures && size(covariances, 3) == nComponents && ...
            ndims(covariances) <= 3;
    case "tied"
        validShape = isequal(size(covariances), [nFeatures, nFeatures]);
    case "diag"
        validShape = isequal(size(covariances), [nComponents, nFeatures]);
    case "spherical"
        validShape = isvector(covariances) && numel(covariances) == nComponents;
        covariances = covariances(:);
end
if ~validShape
    error("retailgmm:InvalidModel", "Covariance shape does not match the model.");
end
if any(type == ["full", "tied"])
    for index = 1:size(covariances, 3)
        covariance = double(covariances(:, :, index));
        if norm(covariance - covariance.', "fro") > 1e-12 * max(1, norm(covariance, "fro"))
            error("retailgmm:InvalidModel", "Covariance matrices must be symmetric.");
        end
    end
end

model = struct("CovarianceType", type, "Weights", weights, ...
    "Means", double(model.Means), "Covariances", double(covariances));
end
