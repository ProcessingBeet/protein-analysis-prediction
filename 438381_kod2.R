library(xgboost)
library(mltools)
library(randomForest)

#dane 
X <- as.data.frame.matrix(read.csv("X_train.csv"))
y <- as.data.frame.array(read.csv("y_train.csv"))
X_pred <- as.data.frame.matrix(read.csv("X_test.csv"))

#pętla do sprawdzenia dokladnosci
set.seed(112154031)

N <- 5 
indexes <- folds(nrow(X), nfolds=N, seed=12153041)
#ustawianie siatek hiperparametrow
rf_grid <- expand.grid(
  mtry = c(2, 3), # Liczba zmiennych losowych wybieranych do podziału węzła
  ntree = c(50, 100, 150), # Liczba drzew w lesie
  nodesize = c(1, 5) # Minimalna liczba obserwacji w węźle końcowym
)

compute_rf <- function(i){
  # Ustalenie parametrów dla bieżącej iteracji
  mtry = rf_grid$mtry[i]
  ntree = rf_grid$ntree[i]
  nodesize = rf_grid$nodesize[i] 
  
  #trenowanie modelu
  RFmodel <- randomForest(X_tr, y_tr, mtry = mtry, ntree = ntree, nodesize = nodesize)
  
  #predykcja
  RF_err_tr = predict(RFmodel, data.matrix(X_tr))
  RF_err_te = predict(RFmodel, data.matrix(X_te))
  #bład na elementach
  RF_err_tr = RF_err_tr - y_tr
  RF_err_te = RF_err_te - y_te
  #błąd średniokw.
  RF_err_tr = (t(RF_err_tr) %*% RF_err_tr) / nrow(data.matrix(X_tr))
  RF_err_te = (t(RF_err_te) %*% RF_err_te) / nrow(data.matrix(X_te))
  
  rm(RFmodel)
  return(c(as.numeric(RF_err_tr), as.numeric(RF_err_te)))
}

# tabelka wynikow
results <- numeric(length(folds))

for(i in 1:N){
  # podzielenie na dane treningowe i testowe
  X_train=X[(indexes-i) != 0, ]; X_test=X[(indexes-i) == 0, ]
  y_train=y[(indexes-i) != 0, ]; y_test=y[(indexes-i) == 0, ]
  
  # XGBoost
  modelxgb <- xgboost(data = as.matrix(X_train), label = y_train, nrounds = 10)
  results_rf <- sapply(1:nrow(rf_grid), compute_rf, USE.NAMES = FALSE)
  
  # walidacja i zapisywanie wynikow
  predictions <- predict(modelxgb, as.matrix(X_test))
  error = y_test - predictions
  accuracy <- sum(t(error %*% error)) / length(y_test)
  
  test_results <- rbind(test_results, accuracy, as.vector(results_rf[2,]))
}
print(results)

#uczenie modelu i generowanie wynikow 
X_big <- X[-1 != 0, ]
y_big <- y[-1 != 0, ]
X_pred <- X_pred[-1 != 0, ]

model <- xgboost(data = as.matrix(X_big), label = y_big, nrounds = 600)

predykcja <- predict(model, as.matrix(X_pred))
predykcja <- sapply(predykcja, function(x) ifelse(x < 0.5, 0, x))

df <- data.frame(Id = seq_along(predykcja)-1, Expected = as.numeric(predykcja))

print(df)
write.csv(df, "438381_predykcja.csv", row.names = FALSE)

#wychodzi gorzej
model <- xgboost(data = as.matrix(X_big), label = y_big, nrounds = 600, n_estimators=150)

predykcja <- predict(model, as.matrix(X_pred))
predykcja <- sapply(predykcja, function(x) ifelse(x < 0.5, 0, x))

df <- data.frame(Id = seq_along(predykcja)-1, Expected = as.numeric(predykcja))

print(df)
write.csv(df, "438381_predykcja.csv", row.names = FALSE)

#tutaj próba tego samego ale z innej strony
model <- xgboost(data = as.matrix(X_big), label = y_big, nrounds = 500, max_depth=10)

predykcja <- predict(model, as.matrix(X_pred))
predykcja <- sapply(predykcja, function(x) ifelse(x < 0.5, 0, x))

df <- data.frame(Id = seq_along(predykcja)-1, Expected = as.numeric(predykcja))

print(df)
write.csv(df, "438381_predykcja.csv", row.names = FALSE)

