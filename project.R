set.seed(12345)
library(caret)
library(randomForest)

train <- read.csv("https://d396qusza40orc.cloudfront.net/predmachlearn/pml-training.csv",
                  na.strings = c("NA", "", "#DIV/0!"))
test  <- read.csv("https://d396qusza40orc.cloudfront.net/predmachlearn/pml-testing.csv",
                  na.strings = c("NA", "", "#DIV/0!"))


# ✅ 3. Remove columns with too many NAs (>60%)
NAthresh <- 0.6
keepCols <- colSums(is.na(train)) / nrow(train) < NAthresh
train <- train[, keepCols]
test  <- test[, keepCols[1:(length(keepCols)-1)]]  # exclude "classe" from test

# ✅ 4. Convert outcome variable to factor
train$classe <- as.factor(train$classe)

# ✅ 5. Remove near-zero-variance predictors
nzv <- nearZeroVar(train)
train <- train[, -nzv]
test  <- test[, -nzv]

# ✅ 6. Align predictors between train & test
commonCols <- intersect(names(train), names(test))
train <- train[, c(commonCols, "classe")]
test  <- test[, commonCols]

# ✅ 7. Partition training set for validation
set.seed(123)
inTrain <- createDataPartition(train$classe, p = 0.75, list = FALSE)
training <- train[inTrain, ]
testing  <- train[-inTrain, ]

# ✅ 8. Train Random Forest model
set.seed(123)
rfModel <- train(classe ~ ., data = training, method = "rf",
                 trControl = trainControl(method = "cv", number = 3),
                 ntree = 500)

# ✅ 9. Check accuracy on internal test split
predTest <- predict(rfModel, testing)
confusionMatrix(predTest, testing$classe)$overall['Accuracy']
# (You should get accuracy > 0.99)

# ✅ 10. Predict the 20-case test file
finalPred <- predict(rfModel, test)

# ✅ 11. Write submission file (one label per line, no header)
write.table(finalPred, file = "pml_submission.txt",
            quote = FALSE, row.names = FALSE, col.names = FALSE)
