#include "ops.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

#include "spdlog/spdlog.h"

#include <limits>
#include <mlir/IR/BuiltinAttributes.h>

namespace picceler {

mlir::LogicalResult DilateOp::verify() {

  auto radius = getRadius();

  auto producer = radius.getDefiningOp();

  if (auto constant = mlir::dyn_cast<mlir::arith::ConstantOp>(producer)) {
    auto valueAttr = constant.getValue();
    if (auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(valueAttr)) {
      int64_t value = intAttr.getInt();
      if (value < 0) {
        // TODO: can we print location of the dilateOp that has this issue / can we report the location of the constant
        // that is given to this?
        spdlog::error("DilateOp expects constant integers in range (0, n) negative integer given. ");

        return mlir::failure();
      }
    } else {
      spdlog::error("Radius of DilateOp is non-integer constant, not allowed!");
      return mlir::failure();
    }
  } else {
    // value of radius is given as runtime integer, cannot verify this
  }

  return mlir::success();
}

void DilateOp::getCanonicalizationPatterns(mlir::RewritePatternSet &results, mlir::MLIRContext *context) {}

mlir::OpFoldResult DilateOp::fold(FoldAdaptor adaptor) {
  if (auto radiusAttr = mlir::dyn_cast_or_null<mlir::IntegerAttr>(adaptor.getRadius())) {
    auto radiusValue = radiusAttr.getInt();
    if (radiusValue == 0) {
      return getInput();
    }
  }
  return {};
}

mlir::Value DilateOp::initializeAccumulator(mlir::OpBuilder &builder, mlir::Location loc) {
  return createFloatConstant(builder, loc, -std::numeric_limits<double>::infinity());
}

mlir::Value DilateOp::accumulate(mlir::OpBuilder &builder, mlir::Location loc, mlir::Value currentAcc,
                                 mlir::Value pixelValue, mlir::Value) {
  return mlir::arith::MaximumFOp::create(builder, loc, currentAcc, pixelValue).getResult();
}

mlir::Value DilateOp::finalizeAccumulator(mlir::OpBuilder &, mlir::Location, mlir::Value finalAcc) { return finalAcc; }

mlir::arith::AtomicRMWKind DilateOp::getReductionKind() { return mlir::arith::AtomicRMWKind::maximumf; }

Result<std::pair<mlir::Value, mlir::Value>> DilateOp::getNeighborhoodSize(mlir::OpBuilder &builder, mlir::Location loc,
                                                                          mlir::ArrayRef<mlir::Value> operands) {
  if (operands.size() < 2) {
    return std::unexpected(CompileError("DilateOp requires at least 2 operands: input image and radius"));
  }

  [[maybe_unused]] auto img = operands[0];
  auto radius = operands[1];

  auto doubleRadius = mlir::arith::AddIOp::create(builder, loc, radius, radius);
  auto neighborhoodSize = mlir::arith::AddIOp::create(builder, loc, doubleRadius, createIntConstant(builder, loc, 1));
  return std::make_pair(neighborhoodSize, neighborhoodSize);
}

} // namespace picceler