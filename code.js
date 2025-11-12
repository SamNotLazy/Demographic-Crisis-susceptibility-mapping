// Define India region (bounding box)
var indiaRegion = ee.Geometry.Rectangle([68, 6, 97, 36]);
indiaRegion=roi;
// Clip layers at the start
var visParams = {min: 0.0, max: 1000.0, palette: ['000000', 'FFFFFF']};

// Demographic data.
var dataset = ee.ImageCollection('CIESIN/GPWv411/GPW_Basic_Demographic_Characteristics').select(0).select('basic_demographic_characteristics');
print(dataset);
var TotalPop = ee.Image(dataset.toList(dataset.size()).get(74)).select('basic_demographic_characteristics').clip(indiaRegion);
var TotalPopF = ee.Image(dataset.toList(dataset.size()).get(75)).select('basic_demographic_characteristics').clip(indiaRegion);
var TotalPopM = ee.Image(dataset.toList(dataset.size()).get(76)).select('basic_demographic_characteristics').clip(indiaRegion);
var TotalElderPop65plus =ee.Image(dataset.toList(dataset.size()).get(51)).select('basic_demographic_characteristics').clip(indiaRegion);
var TotalElderPop15to64B =ee.Image(dataset.toList(dataset.size()).get(18)).select('basic_demographic_characteristics').clip(indiaRegion);
var TotalElderPop15to64F =ee.Image(dataset.toList(dataset.size()).get(19)).select('basic_demographic_characteristics').clip(indiaRegion);
var TotalElderPop15to64M =ee.Image(dataset.toList(dataset.size()).get(20)).select('basic_demographic_characteristics').clip(indiaRegion);
var kids0to15 =ee.Image(dataset.toList(dataset.size()).get(3)).select('basic_demographic_characteristics').clip(indiaRegion);
var kids15to19 =ee.Image(dataset.toList(dataset.size()).get(12)).select('basic_demographic_characteristics').clip(indiaRegion);
var kids0to19 = kids0to15.add(kids15to19).rename('kids0to19');

Map.setCenter(79.1, 19.81, 3);
Map.addLayer(TotalPop, visParams, 'Total Population');
Map.addLayer(TotalPopF, visParams, 'Total Female Population');
Map.addLayer(TotalPopM, visParams, 'Total Male Population');
Map.addLayer(TotalElderPop65plus, visParams, 'Elder Population (65+)');
Map.addLayer(TotalElderPop15to64B, visParams, 'Population Aged 15-64 (Both)');
Map.addLayer(TotalElderPop15to64F, visParams, 'Population Aged 15-64 (Female)');
Map.addLayer(TotalElderPop15to64M, visParams, 'Population Aged 15-64 (Male)');
Map.addLayer(kids0to15, visParams, 'Population Aged 0-15');

// Water data
var water = ee.Image('JRC/GSW1_3/GlobalSurfaceWater').select('occurrence').clip(indiaRegion);
Map.addLayer(water, visParams, 'Water', false);

// MODIS Land Cover data
var dataset = ee.ImageCollection('MODIS/061/MCD12C1');
var cropLands = dataset.select('Land_Cover_Type_1_Percent_Class_12').median().clip(indiaRegion);
Map.addLayer(cropLands, visParams, 'Crop Lands');

var urbanAndBuiltUpLands = dataset.select('Land_Cover_Type_1_Percent_Class_13').median().clip(indiaRegion);
Map.setCenter(6.746, 46.529, 2);
Map.addLayer(urbanAndBuiltUpLands, visParams, 'Urban and Built Lands from Modis');

// Clip layers and stack predictors
var clippedLayers = {
  TotalPop: TotalPop,
  TotalPopF: TotalPopF,
  TotalPopM: TotalPopM,
  TotalElderPop65plus: TotalElderPop65plus,
  TotalElderPop15to64B: TotalElderPop15to64B,
  kids0to15: kids0to15,
  water: water,
  cropLands: cropLands,
  urbanAndBuiltUpLands: urbanAndBuiltUpLands,
};

// Stack predictors and the dependent variable into a single image
var inputStack = ee.Image.cat([
  clippedLayers.TotalPop,
  clippedLayers.TotalPopF,
  clippedLayers.TotalPopM,
  clippedLayers.TotalElderPop65plus,
  clippedLayers.TotalElderPop15to64B,
  clippedLayers.kids0to15,
  clippedLayers.water,
  clippedLayers.cropLands,
  clippedLayers.urbanAndBuiltUpLands
]).rename([
  'TotalPop', 'TotalPopF', 'TotalPopM', 'TotalElderPop65plus',
  'TotalElderPop15to64B', "Kids0to15",'Water', 'CropLands', 'UrbanBuiltUp'
]);

print('Input Stack', inputStack);

// Sample data for training and testing
var sampledData = inputStack.sample({
  region: indiaRegion,
  scale: 10000,
  numPixels: 5000,
  seed: 42
}).filter(ee.Filter.notNull(['TotalPop'])); // Ensure TotalPop is not null

print('Sampled Data', sampledData);

// Add a random column for splitting
sampledData = sampledData.randomColumn('random', 42);

// Split data into training and testing subsets
var split = 0.75;
var trainingData = sampledData.filter(ee.Filter.lt('random', split));
var testingData = sampledData.filter(ee.Filter.gte('random', split));

print('Training Data Size:', trainingData.size());
print('Testing Data Size:', testingData.size());

// Train a regression model
var trainedModel = ee.Classifier.smileRandomForest({
  numberOfTrees: 25
}).setOutputMode('REGRESSION').train({
  features: trainingData,
  classProperty: 'TotalPop',
  inputProperties: [
    'TotalPopF', 'TotalPopM', 'TotalElderPop65plus',
    'TotalElderPop15to64B', 'Water', 'CropLands', 'UrbanBuiltUp'
  ]
});

// Apply the model to testing data
var predictedTesting = testingData.classify(trainedModel);

// Validation: Compute prediction error
var testingResults = predictedTesting.map(function(feature) {
  var actual = ee.Number(feature.get('TotalPop'));
  var predicted = ee.Number(feature.get('classification'));
  var error = predicted.subtract(actual).pow(2); // Squared error
  var absoluteError = predicted.subtract(actual).abs(); // Absolute error
  var residual = actual.subtract(predicted).pow(2); // Residual (squared error)

  return feature.set({
    actual: actual,
    predicted: predicted,
    error: error,
    absoluteError: absoluteError,
    residual: residual
  });
});

print('Testing Results', testingResults);

// Calculate validation metrics
var mse = testingResults.aggregate_mean('error');  // Mean of squared errors
var mae = testingResults.aggregate_mean('absoluteError'); // Mean of absolute errors
var rmse = mse.sqrt(); // Root Mean Squared Error

// Calculate R² Score

// Get actual and predicted values as lists
var actualValues = testingResults.aggregate_array('actual');
var predictedValues = testingResults.aggregate_array('predicted');

// Calculate the mean of actual values
var meanActual = actualValues.reduce(ee.Reducer.mean());

// Calculate total variance (SST)
var totalVariance = actualValues.map(function(val) {
  return ee.Number(val).subtract(meanActual).pow(2);
}).reduce(ee.Reducer.sum());

// Calculate residual sum of squares (SSE)
var residuals = testingResults.aggregate_array('residual');  // Extract residuals (squared errors)

var sse = residuals.reduce(ee.Reducer.sum()).getInfo();  // Get the sum as a number

var r2 = ee.Number(1).subtract(ee.Number(sse).divide(totalVariance));
// Calculate R²


print('Mean Squared Error (MSE):', mse);
print('Mean Absolute Error (MAE):', mae);
print('Root Mean Squared Error (RMSE):', rmse);
print('R² Score:', r2);

// Visualize predicted results on the map
var predictedMap = inputStack.select([
  'TotalPopF', 'TotalPopM', 'TotalElderPop65plus',
  'TotalElderPop15to64B',"Kids0to15", 'Water', 'CropLands', 'UrbanBuiltUp'
]).classify(trainedModel);

Map.addLayer(predictedMap, visParams, 'Predicted Population(Random Forest)');



























// Apply the model to the input data for prediction
var predictedMap = inputStack.select([
  'TotalPopF', 'TotalPopM', 'TotalElderPop65plus',
  'TotalElderPop15to64B',"Kids0to15", 'Water', 'CropLands', 'UrbanBuiltUp'
]).classify(trainedModel);

// Calculate the ratio (Predicted Population / Female Population Aged 15-64)
var ratioMap = predictedMap.divide(TotalElderPop15to64F);

// Classify into three categories based on the ratio thresholds
var riskMap = ratioMap.expression(
  "(ratio > 2.1) ? 1 : (ratio >= 1.2 && ratio <= 2.1) ? 2 : 3", {
    ratio: ratioMap
  }
);







// Threshold for Urban Built-up percentage (adjust as needed)
var urbanThreshold = 5; // Example: Ignore areas with less than 5% urban build-up

// Create a mask based on the Urban Built-up threshold
var urbanMask = inputStack.select('UrbanBuiltUp').gt(urbanThreshold); // Areas with urban build-up > 5%

// Apply the mask to the classification map
var maskedRiskMap = riskMap.updateMask(urbanMask);

// Optionally, mask areas with no population (optional)
var populationMask = inputStack.select('TotalPop').gt(0); // Areas with Total Population > 0

// Combine both masks
var finalMask = urbanMask.and(populationMask);

// Apply the final mask
var riskMap = maskedRiskMap.updateMask(finalMask);








// Display classification
Map.addLayer(riskMap.clip(indiaRegion), {
  min: 1, max: 3, palette: ['green', 'yellow', 'red']
}, 'Risk Classification');

// Map legend for risk classification
var legend = ui.Panel({
  style: {
    position: 'bottom-right',
    padding: '8px',
    backgroundColor: 'white'
  }
});

// Title for the legend
legend.add(ui.Label({
  value: 'Risk Classification',
  style: {
    fontWeight: 'bold',
    fontSize: '14px',
    margin: '0 0 4px 0',
    padding: '0'
  }
}));

// Add color and labels for each risk category
var makeRow = function(color, name) {
  var colorBox = ui.Label({
    style: {
      backgroundColor: color,
      padding: '8px',
      margin: '0 0 4px 0'
    }
  });

  var description = ui.Label({
    value: name,
    style: {margin: '0 0 4px 6px'}
  });

  return ui.Panel({
    widgets: [colorBox, description],
    layout: ui.Panel.Layout.Flow('horizontal')
  });
};

legend.add(makeRow('green', 'Low Risk'));
legend.add(makeRow('yellow', 'Medium Risk'));
legend.add(makeRow('red', 'High Risk'));

// Add the legend to the map
Map.add(legend);




















// Temporal Mapping











// Load population datasets
var pop1975 = ee.Image('JRC/GHSL/P2023A/GHS_POP/1975').rename('pop');
var pop1990 = ee.Image('JRC/GHSL/P2023A/GHS_POP/1990').rename('pop');
var pop2005 = ee.Image('JRC/GHSL/P2023A/GHS_POP/2005').rename('pop');
var pop2020 = ee.Image('JRC/GHSL/P2023A/GHS_POP/2020').rename('pop');

// Function to calculate population change and add more features (optional)
var calculateChange = function(current, future) {
  var popChange = future.subtract(current).rename('pop_change');
  return current.addBands(popChange);
};

// Prepare training data
var train1975 = calculateChange(pop1975, pop1990); // 1975 to 1990
var train1990 = calculateChange(pop1990, pop2005); // 1990 to 2005
var train2005 = calculateChange(pop2005, pop2020); // 2005 to 2020

// Combine all training datasets into an ImageC
var trainingCollection = ee.ImageCollection([train1975, train1990, train2005]);

// Region of interest
var region = ee.Geometry.BBox(68, 6, 97, 37); // Example: India bounding box



// Sample training points from the region
var trainingPoints = trainingCollection.map(function(image) {
  return image.sample({
    region: region,
    scale: 1000, // Scale in meters
    numPixels: 5000, // Number of samples per image
    geometries: true // Include geometries for visualization/debugging
  });
}).flatten();

// Perform linear regression on the combined dataset
var regression = trainingPoints.reduceColumns({
  reducer: ee.Reducer.linearRegression({
    numX: 1, // Three independent variables: pop, pop_change,
    numY: 1  // One dependent variable: future population
  }),
  selectors: ['pop', 'pop_change'] // Include all features here
});

// Extract regression coefficients
var coefficients = ee.Array(regression.get('coefficients'));
print('Coefficients:', coefficients);


// Extract individual coefficients
var coeffs = coefficients.arrayProject([0]).arrayFlatten([['pop', 'pop_change']]);

// Apply the regression model using the coefficients
var predictedPop2035 = coeffs.multiply(ee.Image([pop2020, popChange2020]))
                              .reduce(ee.Reducer.sum());

Map.addLayer(predictedPop2035, {min: 0, max: 500000, palette: ['blue', 'green', 'yellow', 'red']}, 'Predicted Population 2035');



