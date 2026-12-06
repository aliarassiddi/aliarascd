# ============================= REQUIRED PACKAGES ==============================
library(shiny)
library(DT)
library(forecast)
library(tseries)
library(ggplot2)
library(fable)
library(tsibble)
library(dplyr)

# IMPORT IPI DATASET
ipi <- read.csv("IPI/dataIPI/IPI_data.csv", check.names = F)

#DEFINE MONTHLY TIME SERIES DATA
ipi_ts <- ts(ipi$index_sa,
             start = c(2023, 1),
             frequency = 12)

# TRAINING AND TESTING DATA (80:20)
train_size <- floor(0.8 * length(ipi_ts))
train <- head(ipi_ts, train_size)
test <- tail(
  ipi_ts,
  length(ipi_ts) - train_size
)

# SAME DATA FOR MODEL COMPARISON
train_compare <- train
test_compare <- test

h <- length(test)

#CONVERT DATE COLUMN INTO DATE FORMAT (DATA DESCRIPTION)
ipi$date <- as.Date(ipi$date, format = "%d/%m/%Y")

# TRAINING AND TESTING DATA
naive_train <- head(ipi_ts, floor(0.8 * length(ipi_ts)))
naive_test <- tail(ipi_ts, length(ipi_ts) - length(naive_train))

# ========================= NAIVE FORECAST WITH DRIFT ==========================

# TRAINING FORECAST
forecast_train <- rep(NA_real_, length(train))

for (i in 3:length(train)) {
  
  drift <- (
    as.numeric(train[i - 1]) -
      as.numeric(train[1])
  ) / (i - 2)
  
  forecast_train[i] <- as.numeric(train[i - 1]) + drift
}

# TRAINING ERRORS
error_train <- as.numeric(train) - forecast_train

# TRAINING ACCURACY
mse_train <- mean(error_train^2, na.rm = TRUE)
rmse_train <- sqrt(mse_train)
mae_train <- mean(abs(error_train), na.rm = TRUE)

mape_train <- mean(
  abs(error_train / as.numeric(train)),
  na.rm = TRUE
) * 100


# TESTING FORECAST - FIXED ORIGIN
naive_model <- rwf(
  train,
  h = length(test),
  drift = TRUE
)

forecast_test <- as.numeric(naive_model$mean)

# TESTING ERRORS
error_test <- as.numeric(test) - forecast_test

# TESTING ACCURACY
mse_test <- mean(error_test^2)
rmse_test <- sqrt(mse_test)
mae_test <- mean(abs(error_test))
mape_test <- mean(
  abs(error_test / as.numeric(test))
) * 100


# ACCURACY TABLE
accuracy_results <- data.frame(
  Part = c("Training", "Testing"),
  MSE = c(mse_train, mse_test),
  RMSE = c(rmse_train, rmse_test),
  MAE = c(mae_train, mae_test),
  MAPE = c(mape_train, mape_test)
)

accuracy_results[, -1] <- round(
  accuracy_results[, -1],
  3
)

#  OVERALL DATA INTERPRETATION
first_value <- as.numeric(ipi_ts[1])
last_value <- as.numeric(tail(ipi_ts, 1))

overall_change <- last_value - first_value

overall_percentage <- (
  overall_change / first_value
) * 100


# ============================= HOLT'S DAMPED TREND ============================

# ARRANGE DATA CHRONOLOGICALLY
ipi <- ipi[order(ipi$date), ]


# DIVIDE INTO 80% TRAINING AND 20% TESTING DATA
# TRAINING: 28 OBS 
train <- window(
  ipi_ts,
  end = c(2025, 4)
)

# TESTING: 8 OBS
test <- window(
  ipi_ts,
  start = c(2025, 5)
)


# APPLY HOLT'S DAMPED TREND METHOD 

HoltD_fit <- holt(
  train,
  damped = TRUE,
  h = length(test)
)


# FORECAST VALUES
forecast_values <- as.numeric(
  HoltD_fit$mean
)

# ACTUAL TESTING VALUES
actual_values <- as.numeric(test)

# CALCULATE FORECASTING ACCURACY
RMSE <- sqrt(
  mean((actual_values - forecast_values)^2))
MAE <- mean(
  abs(actual_values - forecast_values))
MAPE <- mean(
  abs((actual_values - forecast_values) /
        actual_values)) * 100


# PERFORMANCE TABLE
performance <- data.frame(
  Model = "Holt's Damped Trend",
  RMSE = round(RMSE, 4),
  MAE = round(MAE, 4),
  MAPE = round(MAPE, 4)
)


#PREPARE FORECAST COMPARISON DATA
forecast_data <- data.frame(
  Date = tail(ipi$date, length(test)),
  Actual = actual_values,
  Forecast = forecast_values
)

# ====================== BOX-JENKINS METHODOLOGY (ARIMA) =======================

ipi <- na.omit(ipi) #REMOVE NA

# DATA SPLITTING - TRAINING & TESTING
est_ipi <- head(ipi_ts, floor(0.8 * length(ipi_ts)))
eva_ipi <- tail(ipi_ts, length(ipi_ts) - length(est_ipi))

# FIRST DIFFERENCING
diff_ipi <- diff(est_ipi)

# CONVERT DATA TO TSIBBLE
new_est_ipi <- as_tsibble(est_ipi)
new_eva_ipi <- as_tsibble(eva_ipi)

# ESTIMATE ARIMA(2,1,1)
arima211 <- forecast::Arima(
  est_ipi,
  order = c(2,1,1)
)

# APPLY ARIMA TO TESTING DATA
eva_model <- forecast::forecast(
  arima211,
  h = length(eva_ipi)
)

# RESIDUALS ARIMA
resid_arima211 <- residuals(arima211)
n <- length(resid_arima211)

# FULL DATA ARIMA MODEL
arima_full_model <- forecast::Arima(
  ipi_ts,
  order = c(2, 1, 1)
)

# FUTURE FORECAST
arima_future <- forecast::forecast(
  arima_full_model,
  h = 12
)

# ============================== MODEL COMPARISON ==============================
# Check number of observations
if (length(ipi_ts) != 36) {
  stop("Error: The dataset must contain exactly 36 observations.")
}

# 2. TRAINING AND TESTING DATA (28:8)
total_observations <- length(ipi_ts)
train_size <- 28
test_size <- 8

# Training data: January 2023 - April 2025
train_compare <- window(
  ipi_ts,
  end = time(ipi_ts)[train_size]
)

# Testing data: May 2025 - December 2025
test_compare <- window(
  ipi_ts,
  start = time(ipi_ts)[train_size + 1]
)

# Forecast horizon
h <- length(test_compare)

# FIT FORECASTING MODELS
# Naive Forecast with Drift
naive_model <- rwf(
  train_compare,
  h = h,
  drift = TRUE
)

naive_forecast <- as.numeric(
  naive_model$mean
)


# Holt's Damped Trend
holt_model <- holt(
  train_compare,
  h = h,
  damped = TRUE
)

holt_forecast <- as.numeric(
  holt_model$mean
)


# ARIMA(2,1,1)
arima_model <- Arima(
  train_compare,
  order = c(2, 1, 1)
)

arima_model_forecast <- forecast(
  arima_model,
  h = h
)

arima_forecast <- as.numeric(
  arima_model_forecast$mean
)

# 4. CALCULATE FORECASTING ACCURACY

actual_values <- as.numeric(test_compare)

# RMSE
calculate_rmse <- function(actual, predicted) {
  sqrt(mean((actual - predicted)^2))
}

# MAE
calculate_mae <- function(actual, predicted) {
  mean(abs(actual - predicted))
}

# MAPE
calculate_mape <- function(actual, predicted) {
  mean(abs((actual - predicted) / actual)) * 100
}

# Comparison table
comparison_table <- data.frame(
  
  Model = c(
    "Naive Forecast with Drift",
    "Holt's Damped Trend",
    "ARIMA(2,1,1)"
  ),
  
  RMSE = c(
    calculate_rmse(actual_values, naive_forecast),
    calculate_rmse(actual_values, holt_forecast),
    calculate_rmse(actual_values, arima_forecast)
  ),
  
  MAE = c(
    calculate_mae(actual_values, naive_forecast),
    calculate_mae(actual_values, holt_forecast),
    calculate_mae(actual_values, arima_forecast)
  ),
  
  MAPE = c(
    calculate_mape(actual_values, naive_forecast),
    calculate_mape(actual_values, holt_forecast),
    calculate_mape(actual_values, arima_forecast)
  )
)

# Identify best model using lowest RMSE
best_model <- comparison_table$Model[
  which.min(comparison_table$RMSE)
]

best_rmse <- min(comparison_table$RMSE)

# PREPARE GRAPH DATA

# Testing period: May 2025 - December 2025
forecast_months <- seq(
  as.Date("2023-01-01"),
  by = "month",
  length.out = total_observations
)[(train_size + 1):total_observations]

plot_data <- data.frame(
  
  Month = rep(forecast_months, 4),
  
  IPI = c(
    actual_values,
    naive_forecast,
    holt_forecast,
    arima_forecast
  ),
  
  Model = rep(
    c(
      "Actual IPI",
      "Naive Forecast with Drift",
      "Holt's Damped Trend",
      "ARIMA(2,1,1)"
    ),
    each = h
  )
)


ui <- navbarPage(
  title = "IPI Forecasting",
  id = "main_nav",
  selected = "Home",
  inverse = TRUE,
  collapsible = TRUE,
  
  # CUSTOM Cascading Style Sheet (CSS)
  header = tags$head(
    tags$style(HTML("
    body{
      background-color: #F4F6F9;
      font-family: Arial, sans-serif;
      }
      
    .hero {
        background: linear-gradient(120deg, #10243A, #244967);
        color: white;
        padding: 65px 15px;
        border-radius: 18px;
        margin: 15px;
        }
    "))
  ),
  
  # HOME PAGE
  tabPanel(
    "Home",
    fluidPage(
      div(
        class = "hero",
        h4("STA574 | TIME SERIES ANALYSIS AND FORECASTING"),
        h1(strong("Forecasting Malaysia's Industrial Production Index (IPI)")),
      )
    ),
    
    h4(strong("Group Members:")),
    p("1. NUR FITRI ALIA BINTI RASSIDDI - [2026130129]"),
    p("2. NURFARHAH HANANI BINTI EFFDANIZAM - [2026138101]"),
    p("3. NUHA FAHADA BINTI MOHAMAD NORDIN - [2026129073]"),
    br(),
    h4(strong("Class: ")), 
    p("CS2614C"),
    br(),
    h4(strong("Lecturer Name:")),
    p("DR. SITI MERIAM BINTI ZAHARI"),
    br(),
    h4(strong("Submission Date:")),
    p("06 December 2026")
  ),
  
  tabPanel(
    "Individual Contribution",
    mainPanel(width = 12,
      tags$table(
        class = "table table-bordered table-striped",
        
        tags$thead(
          tags$tr(
            style = "Background-color:#7893AD;
              font-weight: 600;
              color: white",
            tags$th("No.",  style = "width: 8%;"),
            tags$th("Name", style = "width: 22%;"),
            tags$th("Individual Contribution", style = "width: 70%;")
          )
        ),
        
        tags$tbody(
          tags$tr(
            style = "background-color:#B8CCDF",
            tags$td("1"),
            tags$td("Nur Fitri Alia binti Rassiddi"),
            tags$td("My contribution to this project focuses on the preparation of the research objectives, forecasting methodology and conclusion.
              Firstly, I was responsible for formulating the research objectives to provide clear direction and establish what the study aims to achieve.
              Next, I worked on the Box-Jenkins methodology for the ARIMA forecasting model, which involved explaining the procedures used in model identification, parameter estimation and diagnostic checking.
              This methodology provides a systematic approach to developing a suitable forecasting model for Malaysia's Industrial Production Index (IPI).
              Lastly, I prepared the conclusion by summarising the main findings of the study and highlighting the overall outcomes of the forecasting process.
              Besides the report writing, I also contributed to designing the Shiny dashboard interface, including the overall layout, Home page, navigation bar and visual styling to ensure a clear and organised presentation of the project.")
          ),
          
          tags$tr(
            tags$td("2"),
            style = "background-color:#D5E3F0",
            tags$td("Nurfarhah Hanani binti Effdanizam"),
            tags$td("My contribution to this project focuses on several important aspects of forecasting Malaysia's Industrial Production Index (IPI).
              Firstly, I was responsible for developing the problem statement to establish the research focus and direction.
              I also participated in preparing the monthly IPI dataset for time series analysis, including organising the data into a suitable format for forecasting.
              Furthermore, I conducted the model application using Holt's Damped Trend Method, including the division of data into training and testing sets to evaluate its forecasting performance.
              In addition, I performed a comparison of three forecasting models, namely ARIMA, Naive with Drift, and Holt's Damped Trend Method, using RMSE, MAE and MAPE as evaluation measures.
              Based on the comparison results, I contributed to identifying the best-performing forecasting method.
              Lastly, I developed a Shiny web application to present the model application, forecasting performance and future IPI forecasts in an organised and interactive manner."),
          ),
          
          tags$tr(
            style = "background-color:#EAF1F7",
            tags$td("3"),
            tags$td("Nuha Fahada binti Mohamad Nordin"),
            tags$td("My contribution to this project focused on several aspects of the Malaysia Industrial Production Index (IPI) forecasting project.
              My main responsibility was applying the Naive Forecast with Drift method to develop a forecasting model.
              I carried out the forecasting process using Posit Cloud, generated the forecast values, and prepared the relevant graphical outputs to present the forecasting results.
              Besides this main task, I was also responsible for preparing several sections of the project report, including the background of the study, data source, time frequency and coverage period, and Exploratory Time Series Analysis (ETSA).
              These sections involved explaining the study background, describing the dataset, and examining the patterns and trends of the IPI data.
              Overall, my contribution focused on the application of the Naive Forecast with Drift method and the preparation of the related project report sections."),
          )
        )
      )
    )
  ),
  
  # INTRODUCTION - Background of Study, Problem Statement, Objectives
  tabPanel(
    "Introduction",
    mainPanel(width = 12,
      h3(strong("1.1 Background of Study")),
      p("The Industrial Production Index (IPI) is an important economic indicator used to measure changes in the volume of industrial production over time. 
        It provides an overview of the performance and growth of a country's industrial sector and helps assess the overall condition of industrial economic activities."),
      p("In Malaysia, industrial production plays a significant role in supporting economic development.
        The industrial sector comprises major activities such as manufacturing, mining and electricity.
        Changes in industrial production can reflect variations in economic activity, production capacity and demand for industrial goods.
        Therefore, monitoring the performance of this sector is important in understanding Malaysia's industrial development."),
      p("The monthly Industrial Production Index published by the Department of Statistics Malaysia (DOSM) provides information on changes in industrial output over time.
          The index allows users to observe the movement of industrial production and identify periods of growth or decline.
          Monthly data are particularly useful because they provide more frequent information about changes in industrial performance."),
      p("This study focuses on Malaysia's monthly seasonally adjusted Industrial Production Index (IPI).
          Seasonal adjustment helps reduce the influence of recurring seasonal patterns, allowing the underlying movements in industrial production to be examined more clearly.
          By using seasonally adjusted data, the time series can be analysed to understand its patterns and characteristics over the selected observation period."),
      
      br(),
      
      h3(strong("1.2 Problem Statement")),
      p("The Industrial Production Index (IPI) is an important indicator of Malaysia's industrial performance, reflecting changes in the country's manufacturing, mining and electricity sectors.
        Understanding the movement of the IPI is essential for identifying changes in industrial production over time.
        However, fluctuations in industrial activity may make future production levels difficult to predict accurately."),
      p("Therefore, this study examines the time-series pattern of Malaysia's monthly seasonally adjusted IPI and develops forecasting models to estimate future industrial production levels.
        Different forecasting methods may produce varying levels of accuracy when applied to the same dataset.
        Hence, evaluating and comparing their forecasting performance using RMSE, MAE and MAPE is necessary to assess how accurately each model predicts Malaysia's IPI."),
      p("This study uses monthly seasonally adjusted IPI data from January 2023 to December 2025 to analyse its time-series pattern, develop forecasting models and evaluate their forecasting performance."),
   
      br(),
      
      h3(strong("1.3 Objectives")),
      p("1. To examine the time series pattern of Malaysia's Industrial Production Index (IPI) using monthly seasonal adjusted data."),
      p("2. To develop forecasting model using Naive Forecast with Drift, Holt's Method and Box-Jenkins Methodology."),
      p("3. To evaluate and compare the forecasting performance of the selected models using Root Mean Squared Error (RMSE), Mean Absolute Error (MAE) and Mean Absolute Percentage Error (MAPE).")
    )
  ),
  
  # DATA DESCRIPTION - Data Source, Variable Description, Time Frequency and Coverage Period
  tabPanel(
    "Data",
    mainPanel(width = 12,
      h3(strong("Data Description")),
      p("The Industrial Production Index (IPI) dataset was obtained from the Department of Statistics Malaysia (DOSM).
        The dataset consists of monthly observations of Malaysia's Industrial Production Index from January 2023 to December 2025, covering a total of 36 observations."),
      p("This study uses the seasonally adjusted Industrial Production Index (index_sa) as the main variable for time series analysis.
        Seasonally adjusted data is used to reduce the effects of recurring seasonal patterns, allowing the underlying movements and trends in industrial production to be examined more clearly."),
      p("The selected variable represents changes in the level of industrial production in Malaysia over time.
        The data is recorded on a monthly basis and will be used to develop and evaluate different time series forecasting models."),
      
      br(),
      
      h3("Time Series Plot"),
      p("The time series plot is as follows:"),
      plotOutput("plotipi"),
      p("The plot shows an overall upward trend in Malaysia's seasonally adjusted Industrial Production Index from January 2023 to December 2025.
        The index increased from 124.696 in January 2023 to 140.096 in December 2025, indicating an overall improvement in industrial production over the study period. However, some fluctuations can be observed throughout the period, with the index reaching its lowest value of 123.236 in April 2023.
        The highest value was recorded at 140.096 in December 2025. Since the dataset uses seasonally adjusted values, recurring seasonal effects have been reduced.
        Overall, the upward movement suggests a gradual increase in Malaysia's industrial production activity."),
      
      br(),
      
      h3("IPI Dataset"),
      p("The IPI data used in this study is presented in the table below:"),
      DT::dataTableOutput("dataipi")
    )
  ),

  tabPanel(
    "Methodology",
    mainPanel(width = 12,
      # 3.1 NAIVE
      h2(strong("3.1 Naive Forecast with Drift Method")),
      
      h3("Model Description"),
      p("The Naive Forecast with Drift method is a forecasting technique that considers the average change between the first and the last observations.
      This method extends the historical trend to produce future forecasts."),
      
      br(),
      
      h3("Forecasting Formula"),
      withMathJax(
        helpText("$$\\hat{y}_{t+h}=y_t+h\\left(\\frac{y_n-y_1}{n-1}\\right)$$")),
      
      p("Where:"),
      tags$ul(
        tags$li("y_n = Last observed value"),
        tags$li("y_1 = First observed value"),
        tags$li("n = Number of observations"),
        tags$li("h = Forecast horizon"),
        tags$li("y_t = Current observed value")),
      
      br(),
      
      h3("Dataset Information"),
      p("The dataset contains monthly seasonally adjusted Industrial Production Index (IPI) observations from January 2023 until December 2025."),
      
      fluidRow(
        column(
          6,
          wellPanel(
            h4("Training Data"),
            h3(paste(length(train), "Observations")),
            p("January 2023 - June 2025")
          )
        ),
        
        column(
          6,
          wellPanel(
            h4("Testing Data"),
            h3(paste(length(test), "Observations")),
            p("July 2025 - December 2025")
          )
        )
        
      ),
      
      br(),
      
      h3("Exploratory Data Interpretation"),
      textOutput("data_interpretation"),
      
      br(),
      
      h3("Training Forecast Plot"),
      plotOutput("training_plot", height = "450px"),
      
      br(),
      
      h3("Training Interpretation"),
      textOutput("training_interpretation"),
      
      br(),
      
############### METHODOLOGY OF HOLT'S DAMPED TREND ###############
      h2(strong("3.2 Holt's Damped Trend Method")),
      p("For this section, Holt's Damped Trend Method was chosen to forecast Malaysia's IPI.
        This is because it is suitable for time series data that exhibits a trend but does not have a clear seasonal pattern.
        The method estimates both the level and trend of the series, while the damping parameter allows the trend to gradually weaken over the forecast horizon.
        This provides more realistic forecasts by avoiding the assumption that the historical trend will continue indefinitely."),
      
      br(),
      
      h3("3.2.1 Training and Testing Data"),
      
      p("The dataset was divided into training and testing sets using an 80:20 ratio.
      The training data was used to develop the forecasting model, while the testing data was used to evaluate its forecasting performance."),
      
      br(),
      
      fluidRow(
        column(
          width = 6,
          div(
            style = 
              "background-color: #E8E8E8;
              padding: 20px;
              border-radius: 8px;
              margin-bottom: 15px;
              text-align: center;",
            
            h4("Training Data"),
            h2("80%"),
            strong("28 Observations"),
            p("January 2023 - April 2025")
          )
        ),
        
        column(
          width = 6,
          div(
            style = 
              "background-color: #E8E8E8;
              padding: 20px;
              border-radius: 8px;
              margin-bottom: 15px;
              text-align: center;",
            
            h4("Testing Data"),
            h2("20%"),
            strong("8 Observations"),
            p("May 2025 - December 2025")
          )
        )
      ),

      br(),
    
      # ARIMA
      h2(strong("3.3 Box-Jenkins Methodology")),
      p("The Box-Jenkins methodology will be applied to develop an ARIMA model for forecasting Malaysia's Industrial Production Index (IPI).
      The analysis will involve data preparation, model identification, model estimation, model evaluation and model validation before generating future forecasts."),
      h3("3.3.1 Data Preparation"),
      p("The monthly seasonally adjusted IPI data will first be converted into a time series object with a frequency of 12.
      The dataset will then be divided into two subsets, consisting of 80% training data for model development and 20% testing data for forecasting evaluation."),
      h3("3.3.2 Model Identification"),
      p("The characteristics and stationarity of the training data will be examined using time series plots, Autocorrelation Function (ACF) and Partial Autocorrelation Function (PACF) plots.
      The Augmented Dickey-Fuller (ADF), Phillips-Perron (PP) and KPSS tests will also be conducted to determine the stationarity of the series.
      If the series is non-stationary, first-order differencing will be performed.
      Based on the ACF and PACF patterns after differencing, the appropriate ARIMA model orders will be identified."),
      h3("3.3.3 Model Estimation"),
      p("The identified ARIMA(p,d,q) model will be fitted using the training dataset.
      The model parameters will be estimated to describe the relationship between the current and previous observations.
      The fitted model will be used to generate forecasts for the testing dataset.
      Its forecasting performance will be evaluated using three accuracy measures: Root Mean Squared Error (RMSE), Mean Absolute Error (MAE) and Mean Absolute Percentage Error (MAPE).
      These measures will be used to assess the differences between actual and forecasted values."),
      h3("3.3.4 Model Validation"),
      p("The adequacy of the fitted model will be examined through residual analysis.
      The Ljung-Box test will be conducted to determine whether the residuals are independently distributed.
      In addition, the residual ACF and PACF plots will be examined to identify any remaining significant autocorrelation."),
      h3("3.3.5 Future Forecasting"),
      p("The ARIMA model will be used to generate forecasts for the next 12 monthly periods.
      The forecasted IPI values will be presented using graphical and tabular representations to illustrate the expected future movement of Malaysia's Industrial Production Index."),
      )
    ),
 
  # RESULTS OF ANALYSIS
  tabPanel(
    "Results of Time Series Analysis",
    mainPanel(width = 12,
      # RESULTS ANALYSIS FOR NAIVE
      h2(strong("4.1 Result Analysis for Naive Forecast With Drift")),
      h3("Forecast Accuracy Evaluation"),
      p("The forecasting performance is evaluated using Mean Squared Error (MSE), Root Mean Squared Error (RMSE), Mean Absolute Error (MAE) and Mean Absolute Percentage Error (MAPE)."),
      
      br(),
      
      h3("Accuracy Measures"),
      tableOutput("naive_accuracy_table"),
      
      br(),
      
      h3("Accuracy Interpretation"),
      textOutput("naive_accuracy_interpretation"),
      
      br(),
      
      h3("Testing Data: Actual vs Forecast"),
      tableOutput("testing_table"),
      
      br(),
      
      h3("Actual vs Forecast Plot"),
      plotOutput("testing_plot", height = "450px"),
      
      h3("Testing Interpretation"),
      textOutput("testing_interpretation"),
      
      br(),
      
      ############### RESULT ANALYSIS FOR HOLT'S DAMPED TREND ###############
      h2(strong("4.2 Holt's Damped Trend Forecast")),
      
      h3("Forecasting Results"),
      p("The model was fitted using 28 observations from January 2023 to April 2025. The remaining 8 observations from May 2025 to December 2025 were used for testing."),
      plotOutput("forecastplot"),
      
      br(),
      
      h3("Interpretation of Forecasting Results"),
      p("The forecast graph presents the actual IPI values during the testing period alongside the values predicted by Holt's Damped Trend Method.
      The actual series represents the observed industrial production, while the dashed forecast line show the model's predicted values."),
      p("The differences between the actual and forecast values indicate how closely the model can predict Malaysia's IPI during the testing period.
        When the two lines are close to each other, it suggests that the model produces relatively accurate forecasts.
        However, larger gaps between the lines indicate greater forecasting errors."),
      p("Overall, Holt's Damped Trend Method provides forecasts based on the estimated level and damped trend of the training data.
        Its forecasting performance can be further evaluated using RMSE, MAE and MAPE."),
      
      br(),
      
      ##### FORECASTING PERFORMANCE #####
      h3("Forecasting Performance"),
      
      p("The forecasting performance is evaluated using three accuracy measures: Root Mean Square Error (RMSE), Mean Absolute Error (MAE) and Mean Absolute Percentage Error (MAPE). 
        Lower values indicate better forecasting accuracy."),
      DTOutput("performance_table"),
      
      br(),
      
      h3("Actual and Forecasted Values"),
      DTOutput("forecast_table")
    ),

      br(),
    
      ############### RESULTS ANALYSIS FOR ARIMA ###############
      h2(strong("4.3 Box-Jenkins Methodology")),
      
      ############### Step 1: Model Identification ###############
      h3(strong("Step 1: Model Identification")),
      
      br(),
      
      h4("Time Series Plot"),
      plotOutput("timeseries"),
      p("Based on the Time Series Plot of Malaysia's Industrial Production Index (IPI) from 2023 to 2025, the data exhibits a clear increasing trend overall with small to moderate fluctuations and shows no obvious seasonal pattern since the series has already been seasonally adjusted. 
    However, there is one unusual movement, which is a sudden sharp drop followed by an abrupt spike back up around mid-2023. 
    The data is visually non-stationary because the mean is not constant and a trend is still present."),
      
      br(),
      
      h4("ACF Plot"),
      plotOutput("acf_plot"),
      p("Based on the ACF plot, significant positive autocorrelation is observed from Lag 1 to Lag 5, where the spikes exceed the upper confidence band.
      The autocorrelation gradually decreases and becomes negative, with a significant negative spike at Lag 16.
      No clear repeating seasonal pattern is observed in the plot.
      The gradual decay in autocorrelation suggests that the series may be non-stationary."),
      
      br(),
      
      h4("PACF Plot"),
      plotOutput("pacf_plot"),
      p("In the PACF plot, Lag 1 and Lag 2 are identified as significant because their spikes clearly extend outside the upper confidence band.
    Conversely, the rest of the lags are not significant as all subsequent spikes (from Lag 3 to Lag 24) remain within the confidence bands, hovering close to zero."),
      
      br(),
      
      h3("Stationary Tests - Before Differencing"),
      h4("1. Augmented Dickey-Fuller (ADF) Test"),
      verbatimTextOutput("adf_result"),
      p("H0: The time series has a unit root (non-stationary)."),
      p("H1: The time series has no unit root (stationary)."),
      p("Since p-value = 0.599 is greater than or equal to the significant levels of 1%, 5% and 10%. Then fail to reject null hypothesis."),
      p("Therefore, there is insufficient evidence to conclude that the series is stationary."),
      
      br(),
      
      h4("2. Phillips-Perron (PP) Test"),
      verbatimTextOutput("pp_result"),
      p("H0: The time series has a unit root (non-stationary)."),
      p("H1: The time series has no unit root (stationary)."),
      p("Since p-value = 0.01 is less than or equal to the significant levels of 1%, 5% and 10%. Then, reject null hypothesis."),
      p("Therefore, there is enough evidence to conclude that the series is stationary."),
      
      br(),
      
      h4("3. Kwiatkowski-Phillips-Schmidt-Shin (KPSS) Test"),
      verbatimTextOutput("kpss_result"),
      p("H0: The time series has no unit root (stationary)."),
      p("H1: The time series has a unit root (non-stationary)."),
      p("Since p-value = 0.01 is less than or equal to the significant levels of 1%, 5% and 10%. Then, reject null hypothesis."),
      p("Therefore, there is insufficient evidence to conclude that the series is stationary."),
      
      br(),
      
      h4("First Differencing"),
      h4("Time Series Plot After Differencing"),
      plotOutput("diff_plot"),
      p("The first differencing process successfully removed the trend and stabilized the mean around zero.
      Despite one large outlier in 2015, the data now appears much closer to being stationary compared to the original plot."),
      
      br(),
      
      h4("ACF Plot After First Differencing"),
      plotOutput("acf_diff"),
      p("Since there is one significant spike at lag 1 on ACF plot, that suggest the order of MA is 1, MA(1)." ),
      
      br(),
      
      h4("PACF Plot After First Differencing"),
      plotOutput("pacf_diff"),
      p("Since there is two significant spike at lag 1 and lag 2 on PACF plot, that suggest the order of AR is 2, AR(2)"),
      
      br(),
      
      h3("Stationarity Test - After Differencing"),
      h4("1. Augmented Dickey-Fuller (ADF) Test"),
      verbatimTextOutput("adf_diff"),
      p("H0: The time series has a unit root (non-stationary)."),
      p("H1: The time series has no unit root (stationary)."),
      p("Since p-value = 0.01 is less than or equal to the significant levels of 1%, 5% and 10%. Then, reject null hypothesis."),
      p("Therefore, there is enough evidence to conclude that the series is stationary."),
      
      br(),
      
      h4("2. Phillips-Perron (PP) Test"),
      verbatimTextOutput("pp_diff"),
      p("H0: The time series has a unit root (non-stationary)."),
      p("H1: The time series has no unit root (stationary)."),
      p("Since p-value = 0.01 is less than or equal to the significant levels of 1%, 5% and 10%. Then, reject null hypothesis."),
      p("Therefore, there is enough evidence to conclude that the series is stationary."),
      
      br(),
      
      h4("3. Kwiatkowski-Phillips-Schmidt-Shin (KPSS) Test"),
      verbatimTextOutput("kpss_diff"),
      p("H0: The time series has no unit root (stationary)."),
      p("H1: The time series has a unit root (non-stationary)."),
      p("Since p-value = 0.01 is less than or equal to the significant levels of 1%, 5% and 10%. Then, reject null hypothesis."),
      p("Therefore, there is insufficient evidence to conclude that the series is stationary."),
      
      br(),
      
      p("Based on the ACF plot, the suggested MA order (q) is 1, while the PACF plot suggests an AR order (p) of 2.
      Since the time series requires first-order differencing, the differencing order (d) is 1.
      Therefore, the proposed model is ARIMA (2,1,1)."),
      
      br(),
      
      ############### Step 2: MODEL ESTIMATION ###############
      h3(strong("Step 2: Model Estimation")),
      
      h4("Model Estimation of ARIMA(2,1,1)"),
      verbatimTextOutput("model_report"),
      
      h4("Model Evaluation"),
      tableOutput("eva_report"),
      
      br(),
      
      
      ############### STEP 3: MODEL VALIDATION ###############
      h3(strong("Step 3: Model Validation")),
      
      h4("Ljung-Box Test"),
      verbatimTextOutput("ljungbox_result"),
      p("H0: The reisduals are white noise."),
      p("H1: The reisduals are not white noise"),
      p("Since p-value = 0.5851 is greater than or equalto the significant levels of 1%, 5% and 10%. Then, fail to reject null hypothesis."),
      p("Therefore, there is enough evidence to conclude that the residuals are white noise."),
      
      br(),
      
      h4("Residual ACF Plot"),
      plotOutput("resid_acf"),
      
      br(),
      
      h4("Residual PACF Plot"),
      plotOutput("resid_pacf"),
      
      p("Based on ACF and PACF plot of residuals, there no significant spikes observed.
      Hence, the reisduals are white noise."),
      
      br(),
      
      ############### STEP 4: MODEL APPLICATION ###############
      h3(strong("Step 4: Model Application")),
      
      h4("Future Forecast"),
      plotOutput("arima_future_plot"),
      tableOutput("arima_future_table")
    ),
  
#################### MODEL COMPARISON ####################
  tabPanel(
  "Model Comparison",
  mainPanel(width = 12,
  h3(strong("Comparison of Three Forecasting Methods")),
  p("Monthly seasonally adjusted Industrial Production Index (IPI)"),
  p("The dataset is divided into 28 training observations and 8 testing observations."),

  br(),

# KPI CARDS
fluidRow(
  column(
    4,
    wellPanel(
      h4("Training Observations"),
      h2(length(train_compare)),
      p("January 2023 - April 2025")
    )
  ),
  
  column(
    4,
    wellPanel(
      h4("Testing Observations"),
      h2(length(test_compare)),
      p("May 2025 - December 2025")
    )
  ),
  
  column(
    4,
    wellPanel(
      h4("Best Forecasting Model"),
      h3(textOutput("best_model")),
      p("Based on the lowest RMSE")
    )
  )
),

br(),

# DATA SPLIT INFORMATION
h3("Training and Testing Data"),

p("Training period: January 2023 - April 2025"),

p("Testing period: May 2025 - December 2025"),

p(
  paste0(
    "Total observations: ",
    total_observations,
    " | Training: ",
    length(train_compare),
    " | Testing: ",
    length(test_compare)
  )
),

br(),

# MODEL ACCURACY TABLE
h3("Forecasting Accuracy Comparison"),

p("Lower RMSE, MAE and MAPE values indicate better forecasting accuracy."),
DTOutput("accuracy_table"),

br(),

# RMSE GRAPH
h3("RMSE Comparison"),
plotOutput(
  "rmse_plot",
  height = "400px"
),

br(),

# FORECAST GRAPH
h3("Forecasting Performance"),
p("The graph compares actual IPI values with forecasts generated by the three models during the testing period."),

plotOutput(
  "forecast_plot",
  height = "500px"
),

br(),

# INTERPRETATION
h3("Model Comparison Interpretation"),
textOutput("interpretation"),

br(),

# DATASET
h4("Dataset"),
DTOutput("dataset_table")
)
),

#################### FUTURE FORECAST ####################
tabPanel(
  "Future Forecast",
  mainPanel(width = 12,
            selectInput(
              "selected_method",
              "Select Forecasting Method:",
              choices = c(
                "Naive Forecast with Drift",
                "Holt's Damped Trend",
                "ARIMA(2,1,1)"
              ),
              selected = "Naive Forecast with Drift"
            ),
            
            sliderInput(
              "forecast_h",
              "Forecast Horizon (Months):",
              min = 1,
              max = 36,
              value = 12
            ),
            
            plotOutput("future_forecast_plot"),
            
            h4("Forecast Interpretation"),
            uiOutput("future_interpretation"),
            
            br(),
            
            h4("Forecast Values"),
            tableOutput("future_forecast_table"),
  )
),


tabPanel(
  "Conclusion",
  mainPanel(width = 12,
    h2(strong("Conclusion")),
    p("This study was conducted to examine the time series pattern and develop forecasting models for Malaysia's Industrial Production Index (IPI) using monthly seasonally adjusted data from January 2023 to December 2025.
    A total of 36 observations were used in this study.
    Based on the exploratory time series analysis, the IPI demonstrated an overall increasing trend throughout the observation period, although some fluctuations were observed.
    The index increased from 124.696 in January 2023 to 140.096 in December 2025, indicating an overall improvement in Malaysia's industrial production during the selected period."),
    p("Furthermore, three forecasting methods were developed and applied in this study, namely Naive Forecast with Drift, Holt's Damped Trend Method and ARIMA(2,1,1).
      The Naive Forecast with Drift method was used to project future IPI values based on the average historical movement of the series, while Holt's Damped Trend Method incorporated a damped trend component to account for the underlying movement in the data.
      Meanwhile, the ARIMA model was developed using the Box-Jenkins methodology, which involved examining the stationarity of the series, performing first-order differencing, identifying the appropriate model order, estimating the model parameters and conducting diagnostic checking.
      The Ljung-Box test for the selected ARIMA model produced a p-value of 0.5851, indicating insufficient evidence to reject the null hypothesis of no residual autocorrelation."),
    p("In addition, the forecasting performance of the three models was evaluated using Root Mean Squared Error (RMSE), Mean Absolute Error (MAE) and Mean Absolute Percentage Error (MAPE).
    Based on the comparison results, the Naive Forecast with Drift method was identified as the best-performing forecasting model because it produced the lowest RMSE among the three methods.
    This indicates that the model provided the closest forecast values to the actual IPI observations based on the RMSE evaluation during the testing period."),
    p("Overall, this study demonstrates the application of different time series forecasting techniques in analysing and predicting Malaysia's Industrial Production Index.
    The Naive Forecast with Drift method was subsequently used to generate future IPI forecasts based on the average historical movement of the series.
    In addition, the developed Shiny application provides an interactive platform for presenting the time series analysis, comparing forecasting performance and visualising future IPI forecasts.
    Nevertheless, the forecast results should be interpreted as estimates based on historical observations, as actual industrial production may be influenced by various economic factors and unexpected changes."),
  ),
)
)
      

server <- function(input, output){
############### DATA ###############
  #TIME SERIES PLOT
  output$plotipi <- renderPlot({
    plot(
      ipi$date,
      ipi$index_sa,
      type = "l",
      col = "#2F6596",
      lwd = 2,
      main = "Malaysia Industrial Production Index (IPI)",
      xlab = "Year",
      ylab = "Seasonally Adjusted IPI"
    )
    grid(col = "gray85")
  })
  
  #DATA IPI TABLE 
  output$dataipi <- DT::renderDataTable({
    DT::datatable(
      ipi[, c("date", "index_sa")],
      colnames = c("Date", "Seasonally Adjusted IPI"),
      options = list(
        pageLength = 10,
        scrollX = TRUE
      ),
      class = "display compact stripe hover"
    )
  })

############### METHODOLOGY ###############
  # DATA INTERPRETATION
  output$data_interpretation <- renderText({
    
    direction <- if (overall_change > 0) {
      "increased"
    } else if (overall_change < 0) {
      "decreased"
    } else {
      "remained unchanged"
    }
    
    paste0(
      "The IPI started at ",
      round(first_value, 3),
      " and ended at ",
      round(last_value, 3),
      ". Overall, the index ",
      direction,
      " by ",
      round(abs(overall_change), 3),
      " index points (",
      round(abs(overall_percentage), 2),
      "%) over the observation period. ",
      "This indicates the overall direction of the IPI ",
      "between January 2023 and December 2025."
    )
    
  })
  # TRAINING PLOT
  output$training_plot <- renderPlot({
    
    plot(
      train,
      type = "o",
      col = "black",
      lwd = 2,
      pch = 16,
      main = "Naive Forecast with Drift - Training Data",
      xlab = "Year",
      ylab = "Industrial Production Index"
    )
    
    lines(
      ts(
        forecast_train,
        start = start(train),
        frequency = 12
      ),
      col = "blue",
      lwd = 2,
      lty = 2
    )
    
    legend(
      "topleft",
      legend = c("Actual", "Forecast"),
      col = c("black", "blue"),
      lty = c(1, 2),
      lwd = 2,
      pch = c(16, NA)
    )
  })
  
  # TRAINING INTERPRETATION
  output$training_interpretation <- renderText({
    
    paste0(
      "The training plot compares the actual IPI values ",
      "with the fitted forecasts generated by the Naive ",
      "Forecast with Drift method. The forecast values ",
      "follow the average historical movement of the ",
      "training observations. The first two observations ",
      "do not have fitted forecast values because the ",
      "method requires previous observations to calculate ",
      "the drift. The training RMSE is ",
      round(rmse_train, 3),
      " and the training MAE is ",
      round(mae_train, 3),
      ". These values describe the average size of ",
      "forecast errors in the training data."
    )
  })
  
############### RESULTS ANALYSIS ###############
# NAIVE PROCESS
  # ACCURACY TABLE
  output$naive_accuracy_table <- renderTable({
    accuracy_results
    }, 
  striped = TRUE, bordered = TRUE, spacing = "m")
  
  # ACCURACY INTERPRETATION
  output$naive_accuracy_interpretation <- renderText({
    comparison <- if (rmse_test > rmse_train) {
      "The testing RMSE is higher than the training RMSE, indicating larger forecast errors in the testing period."
    } else if (rmse_test < rmse_train) {
      "The testing RMSE is lower than the training RMSE, indicating smaller forecast errors in the testing period."
    } else {
      "The training and testing RMSE values are equal."
    }
    
    paste0(
      "The training RMSE is ",
      round(rmse_train, 3),
      ", while the testing RMSE is ",
      round(rmse_test, 3),
      ". The testing MAE is ",
      round(mae_test, 3),
      " and the testing MAPE is ",
      round(mape_test, 2),
      "%. MAPE represents the average absolute forecast error ",
      "as a percentage of the actual values. ",
      comparison,
      " In general, lower RMSE, MAE and MAPE values indicate ",
      "better forecasting accuracy. The testing results are ",
      "particularly important because they evaluate forecasts ",
      "against observations not used to estimate the initial ",
      "training forecasts."
    )    
})
  
# TESTING TABLE
  # TESTING TABLE - NAIVE FORECAST WITH DRIFT
  output$testing_table <- renderTable({
    
    # Use saved Naive testing data
    actual <- as.numeric(naive_test)
    
    # Recalculate forecast values
    predicted <- numeric(length(actual))
    
    for (i in seq_along(actual)) {
      
      available_data <- c(
        as.numeric(naive_train),
        actual[seq_len(i - 1)]
      )
      
      n <- length(available_data)
      
      drift <- (
        available_data[n] - available_data[1]
      ) / (n - 1)
      
      predicted[i] <- available_data[n] + drift
    }
    
    # Generate testing months
    test_months <- format(
      seq(
        as.Date("2025-07-01"),
        by = "month",
        length.out = length(actual)
      ),
      "%B %Y"
    )
    
    # Display table
    data.frame(
      Month = test_months,
      Actual = round(actual, 3),
      Forecast = round(predicted, 3),
      Error = round(actual - predicted, 3)
    )
    
  }, striped = TRUE, bordered = TRUE, spacing = "m")

# TESTING PLOT
output$testing_plot <- renderPlot({
  
  plot(
    ipi_ts,
    type = "o",
    col = "black",
    lwd = 2,
    pch = 16,
    main = "Actual vs Forecast - Testing Data",
    xlab = "Year",
    ylab = "Industrial Production Index"
  )
  
  lines(
    ts(
      forecast_test,
      start = start(naive_test),
      frequency = 12
    ),
    col = "red",
    lwd = 2,
    lty = 2,
    type = "o",
    pch = 17
  )
  
  legend(
    "topleft",
    legend = c("Actual", "Forecast"),
    col = c("black", "red"),
    lty = c(1, 2),
    lwd = 2,
    pch = c(16, 17)
  )
})

# TESTING INTERPRETATION
output$testing_interpretation <- renderText({
  test_difference <- mean(error_test)
  error_direction <- if (test_difference > 0) {
    "The actual values were, on average, higher than the forecast values."
  } else if (test_difference < 0) {
    "The actual values were, on average, lower than the forecast values."
  } else {
    "The average forecast error was zero."
  }
  
  paste0(
    "The testing plot compares the actual IPI values with ",
    "the forecast values from July 2025 to December 2025. ",
    error_direction,
    " The testing RMSE is ",
    round(rmse_test, 3),
    " and the testing MAE is ",
    round(mae_test, 3),
    ". These measures help evaluate how closely the ",
    "forecast values match the actual observations."
  )
})

# HOLT'S PROCESS
# --------------------------------------------------------
# Actual versus forecast plot
# --------------------------------------------------------

output$forecastplot <- renderPlot({
  
  ggplot(
    forecast_data,
    aes(x = Date)
  ) +
    
    geom_line(
      aes(
        y = Actual,
        colour = "Actual IPI"
      ),
      linewidth = 1
    ) +
    
    geom_line(
      aes(
        y = Forecast,
        colour = "Holt's Damped Trend"
      ),
      linewidth = 1,
      linetype = "dashed"
    ) +
    
    labs(
      title = "Actual vs Forecasted IPI",
      x = "Date",
      y = "Industrial Production Index",
      colour = "Series"
    ) +
    
    theme_minimal()
  
})


# --------------------------------------------------------
# Display forecasting performance
# --------------------------------------------------------

output$performance_table <- renderDT({
  
  datatable(
    performance,
    options = list(
      searching = FALSE,
      paging = FALSE,
      info = FALSE
    )
  )
})


# Display actual and forecast values
output$forecast_table <- renderDT({
  
  datatable(
    forecast_data,
    options = list(
      pageLength = 8,
      searching = FALSE
    )
  )
})


  ############### ARIMA PROCESS ###############
  ############### STEP 1: MODEL IDENTIFICATION ###############
  #TIME SERIES PLOT
  output$timeseries <- renderPlot({
    plot(ipi_ts,
         main = "Malaysia's Industrial Production Index (IPI)",
         xlab = "Year",
         ylab = "Seasonally Adjusted IPI",
         col = "blue",
         lwd = 2)
  })
  
  #ACF PLOT
  output$acf_plot <- renderPlot({
    ggAcf(est_ipi,
          main = "ACF of Malaysia's IPI")
  })
  
  #PACF PLOT
  output$pacf_plot <- renderPlot({
    ggPacf(est_ipi,
           main = "PACF of Malaysia's IPI")
  })
  
  #STATIONARITY TEST - BEFORE DIFFERENCING
  #ADF TEST
  output$adf_result <- renderPrint({
    adf.test(est_ipi)
  })
  
  #PP TEST
  output$pp_result <- renderPrint({
    pp.test(est_ipi)
  })
  
  #KPSS TEST
  output$kpss_result <- renderPrint({
    kpss.test(est_ipi)
  })
  
  #FIRST DIFFERENCING PLOT
  output$diff_plot <- renderPlot({
    plot(diff_ipi,
         main = "First Differencing of IPI",
         ylab = "Differencing Seasonally Adjusted IPI",
         xlab = "Year",
         col = "blue",
         lwd = 2)
  })
  
  #ACF PLOT AFTER DIFFERENCING
  output$acf_diff <- renderPlot({
    ggAcf(diff_ipi)
  })
  
  #PACF PLOT AFTER DIFFERENCING
  output$pacf_diff <- renderPlot({
    ggPacf(diff_ipi)
  })
  
  #STATIONARITY TEST - AFTER DIFFERENCING
  #ADF TEST
  output$adf_diff <- renderPrint({
    adf.test(diff_ipi)
  })
  
  #PP TEST
  output$pp_diff <- renderPrint({
    pp.test(diff_ipi)
  })
  
  #KPSS TEST
  output$kpss_diff <- renderPrint({
    kpss.test(diff_ipi)
  })
  
  
  ############### STEP 2: MODEL ESTIMATION ###############
  #MODEL REPORT
  output$eva_report <- renderTable({
    
    actual <- as.numeric(eva_ipi)
    predicted <- as.numeric(eva_model$mean)
    
    data.frame(
      Model = "ARIMA(2,1,1)",
      RMSE = round(sqrt(mean((actual-predicted)^2)), 3),
      MAE = round(mean(abs(actual-predicted)), 3),
      MAPE = round(mean(abs((actual-predicted)/actual))*100, 3)
    )
    
  })
  
  
  ############### STEP 3: MODEL VALIDATION ###############
  
  # L-JUNG BOX TEST
  ljung_box <- Box.test(
    as.numeric(resid_arima211),
    lag = floor(sqrt(n)),
    type = "Ljung-Box",
    fitdf = 3
  )
  
  # RESIDUAL ACF PLOT
  output$resid_acf <- renderPlot({
    ggAcf(resid_arima211) +
      labs(title = NULL)
  })
  
  # RESIDUAL PACF PLOT
  output$resid_pacf <- renderPlot({
    ggPacf(resid_arima211) +
      labs(title = NULL)
  })
  
  ############### STEP 4: MODEL APPLICATION ###############
  #FORECAST PLOT
  output$arima_future_plot <- renderPlot({
    
    autoplot(arima_future) +
      
      labs(
        title = "Future Forecast using ARIMA(2,1,1)",
        x = "Year",
        y = "Industrial Production Index"
      ) +
      
      theme_minimal()
    
  })
  
  output$arima_future_table <- renderTable({
    
    data.frame(
      Month = format(
        seq(
          as.Date("2026-01-01"),
          by = "month",
          length.out = 12
        ),
        "%B %Y"
      ),
      
      Forecast = round(
        as.numeric(arima_future$mean),
        2
      )
    )
    
  })

  #################### MODEL COMPARISON ####################
  # Best forecasting model
  output$best_model <- renderText({
    
    best_model
    
  })
  
  
  # Forecasting accuracy table
  output$accuracy_table <- renderDT({
    
    accuracy_display <- comparison_table
    
    accuracy_display[, -1] <- round(
      accuracy_display[, -1],
      3
    )
    
    datatable(
      accuracy_display,
      rownames = FALSE,
      options = list(
        pageLength = 5,
        searching = FALSE,
        lengthChange = FALSE
      )
    )
    
  })
  
  
  # RMSE comparison graph
  output$rmse_plot <- renderPlot({
    
    ggplot(
      comparison_table,
      aes(
        x = Model,
        y = RMSE
      )
    ) +
      
      geom_col() +
      
      geom_text(
        aes(label = round(RMSE, 3)),
        vjust = -0.5
      ) +
      
      labs(
        title = "RMSE of Forecasting Models",
        x = "Forecasting Model",
        y = "RMSE"
      ) +
      
      theme_minimal() +
      
      theme(
        axis.text.x = element_text(
          angle = 15,
          hjust = 1
        )
      )
    
  })
  
  
  # Forecasting performance graph
  output$forecast_plot <- renderPlot({
    
    ggplot(
      plot_data,
      aes(
        x = Month,
        y = IPI,
        color = Model
      )
    ) +
      
      geom_line(linewidth = 1) +
      
      geom_point(size = 2) +
      
      labs(
        title = "Actual vs Forecasted Malaysia IPI",
        x = "Month",
        y = "IPI",
        color = "Model"
      ) +
      
      theme_minimal()
    
  })
  
  
  # Model comparison interpretation
  output$interpretation <- renderText({
    
    paste0(
      "The dataset was divided into 28 training observations ",
      "and 8 testing observations. Based on the forecasting ",
      "accuracy results, ",
      best_model,
      " is identified as the best forecasting method because ",
      "it produces the lowest RMSE of ",
      round(best_rmse, 3),
      ". A lower RMSE indicates that the forecast values are ",
      "closer to the actual IPI observations during the ",
      "testing period."
    )
    
  })
  
  
  # Display original dataset
  output$dataset_table <- renderDT({
    
    datatable(
      ipi,
      options = list(
        pageLength = 10,
        scrollX = TRUE
      )
    )
    
  })
  
  
############### FUTURE FORECAST ##############
  # FUTURE FORECAST VALUES
  future_values <- reactive({
    
    h <- input$horizon
    
    last_value + (1:h) * drift_full
    
  })
  # FUTURE FORECAST PLOT
  output$future_plot <- renderPlot({
    
    forecast_values <- future_values()
    
    future_ts <- ts(
      forecast_values,
      start = c(2026, 1),
      frequency = 12
    )
    
    plot(
      ipi_ts,
      type = "o",
      col = "black",
      lwd = 2,
      pch = 16,
      xlim = c(2023, 2027),
      ylim = range(c(as.numeric(ipi_ts), forecast_values)),
      main = "Future Forecast using Naive with Drift",
      xlab = "Year",
      ylab = "Industrial Production Index"
    )
    
    lines(
      future_ts,
      col = "blue",
      lwd = 2,
      lty = 2,
      type = "o",
      pch = 17
    )
    
    legend(
      "topleft",
      legend = c("Historical Data", "Future Forecast"),
      col = c("black", "blue"),
      lty = c(1, 2),
      lwd = 2,
      pch = c(16, 17)
    )
    
  })
  # FUTURE FORECAST TABLE
  output$future_table <- renderTable({
    
    forecast_values <- future_values()
    
    future_months <- format(
      seq(
        as.Date("2026-01-01"),
        by = "month",
        length.out = length(forecast_values)
      ),
      "%B %Y"
    )
    
    data.frame(
      Month = future_months,
      Forecast = round(forecast_values, 3)
    )
    
  }, striped = TRUE, bordered = TRUE, spacing = "m")
  # FUTURE FORECAST INTERPRETATION
  output$future_interpretation <- renderText({
    
    forecast_values <- future_values()
    
    direction <- if (drift_full > 0) {
      "an increasing"
    } else if (drift_full < 0) {
      "a decreasing"
    } else {
      "stable"
    }
    
    paste0(
      "Based on the Naive Forecast with Drift method, ",
      "the projected IPI indicates ",
      direction,
      " direction because the estimated average drift is ",
      round(drift_full, 4),
      " index points per month. The forecast starts at ",
      round(forecast_values[1], 3),
      " and reaches ",
      round(tail(forecast_values, 1), 3),
      " after ",
      input$horizon,
      " months. These values are projections based on ",
      "the average historical change in the observed data. ",
      "They should be interpreted as estimates rather than ",
      "guaranteed future outcomes."
    )
  })
  
#### FUTURE FORECAST ###
  
  future_forecasts <- reactive({
    
    h <- input$forecast_h
    
    # Select forecasting method
    if (input$selected_method == "Naive Forecast with Drift") {
      
      model <- rwf(
        ipi_ts,
        h = h,
        drift = TRUE
      )
      
    } else if (input$selected_method == "Holt's Damped Trend") {
      
      model <- holt(
        ipi_ts,
        h = h,
        damped = TRUE
      )
      
    } else if (input$selected_method == "ARIMA(2,1,1)") {
      
      fitted_model <- Arima(
        ipi_ts,
        order = c(2, 1, 1)
      )
      
      model <- forecast(
        fitted_model,
        h = h
      )
    }
    
    # Historical dates
    historical_dates <- seq(
      as.Date("2023-01-01"),
      by = "month",
      length.out = length(ipi_ts)
    )
    
    # Future forecast dates
    future_dates <- seq(
      max(historical_dates),
      by = "month",
      length.out = h + 1
    )[-1]
    
    list(
      historical = data.frame(
        Month = historical_dates,
        IPI = as.numeric(ipi_ts)
      ),
      
      future = data.frame(
        Month = future_dates,
        Forecast = as.numeric(model$mean)
      )
    )
  })
  
  output$future_forecast_plot <- renderPlot({
    
    df <- future_forecasts()
    
    ggplot() +
      
      # Historical Data
      geom_line(
        data = df$historical,
        aes(x = Month, y = IPI, color = "Historical Data"),
        linewidth = 0.8
      ) +
      
      geom_point(
        data = df$historical,
        aes(x = Month, y = IPI, color = "Historical Data"),
        size = 2
      ) +
      
      # Future Forecast
      geom_line(
        data = df$future,
        aes(x = Month, y = Forecast, color = "Future Forecast"),
        linewidth = 0.9,
        linetype = "dashed"
      ) +
      
      geom_point(
        data = df$future,
        aes(x = Month, y = Forecast, color = "Future Forecast"),
        shape = 17,
        size = 2.5
      ) +
      
      scale_color_manual(
        name = "",
        values = c(
          "Historical Data" = "black",
          "Future Forecast" = "blue"
        )
      ) +
      
      scale_x_date(
        date_breaks = "1 year",
        date_labels = "%Y"
      ) +
      
      labs(
        title = paste(
          "Future Forecast using",
          input$selected_method
        ),
        x = "Year",
        y = "Industrial Production Index"
      ) +
      
      theme_minimal() +
      
      theme(
        plot.title = element_text(
          hjust = 0.5,
          face = "bold"
        ),
        legend.position = "top"
      )
    
  })
  
  output$future_interpretation <- renderUI({
    
    df <- future_forecasts()
    
    forecast_values <- df$future$Forecast
    
    first_value <- forecast_values[1]
    last_value <- forecast_values[length(forecast_values)]
    
    if (last_value > first_value) {
      trend <- "an increasing trend"
    } else if (last_value < first_value) {
      trend <- "a decreasing trend"
    } else {
      trend <- "a relatively stable trend"
    }
    
    if (input$selected_method == "Naive Forecast with Drift") {
      
      explanation <- paste(
        "Based on the Naive Forecast with Drift method, ",
        "Based on Naive Forecast with Drift Method, the forecast indicates ",
        trend,
        " in Malaysia's Industrial Production Index (IPI) over the selected forecast period.\n\n",
        
        "The forecast begins at approximately ",
        round(first_value, 2),
        " and ends at approximately ",
        round(last_value, 2),
        ".\n\n",
        
        "The naive trend component allows the projected trend to gradually weaken over time. ",
        "However, actual future IPI values may differ from the forecasted values."
      )
      
    } else if (input$selected_method == "Holt's Damped Trend") {
      
      explanation <- paste(
        "Based on Holt's Damped Trend Method, the forecast indicates ",
        trend,
        " in Malaysia's Industrial Production Index (IPI) over the selected forecast period.\n\n",
        
        "The forecast begins at approximately ",
        round(first_value, 2),
        " and ends at approximately ",
        round(last_value, 2),
        ".\n\n",
        
        "The damped trend component allows the projected trend to gradually weaken over time. ",
        "However, actual future IPI values may differ from the forecasted values."
      )
      
    } else {
      
      explanation <- paste(
        "Based on ARIMA(2,1,1) Method, the forecast indicates ",
        trend,
        " in Malaysia's Industrial Production Index (IPI) over the selected forecast period.\n\n",
        
        "The forecast begins at approximately ",
        round(first_value, 2),
        " and ends at approximately ",
        round(last_value, 2),
        ".\n\n",
        
        "The ARIMA(2,1,1) trend component allows the projected trend to gradually weaken over time. ",
        "However, actual future IPI values may differ from the forecasted values."
      )
    }
    
    tagList(
      p(explanation),
    )
  })
  
  output$future_forecast_table <- renderTable({
    
    df <- future_forecasts()
    
    result <- data.frame(
      Month = format(df$future$Month, "%B %Y"),
      Forecasted_IPI = round(df$future$Forecast, 2)
    )
    
    result
    
  })  
}


#RUN THE APPLICATION
shinyApp(ui = ui, server = server)