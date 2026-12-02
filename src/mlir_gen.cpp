#include "mlir_gen.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>

#include "llvm/ADT/APFloat.h"

#include "spdlog/spdlog.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dialect.h"
#include "mlir/Dialect/Math/IR/Math.h"

#include "ops.h"
#include "types.h"

namespace picceler {

enum class BinaryOperatorType : uint8_t {
  Add,
  Sub,
  Mul,
  Div,
  Equal,
  NotEqual,
  LessThan,
  LessEqual,
  GreaterThan,
  GreaterEqual
};

inline BinaryOperatorType getBinaryOpType(const std::string &opStr) {
  if (opStr == "+")
    return BinaryOperatorType::Add;
  if (opStr == "-")
    return BinaryOperatorType::Sub;
  if (opStr == "*")
    return BinaryOperatorType::Mul;
  if (opStr == "/")
    return BinaryOperatorType::Div;
  if (opStr == "==")
    return BinaryOperatorType::Equal;
  if (opStr == "!=")
    return BinaryOperatorType::NotEqual;
  if (opStr == "<")
    return BinaryOperatorType::LessThan;
  if (opStr == "<=")
    return BinaryOperatorType::LessEqual;
  if (opStr == ">")
    return BinaryOperatorType::GreaterThan;
  if (opStr == ">=")
    return BinaryOperatorType::GreaterEqual;

  throw std::runtime_error("Unsupported binary operator: " + opStr);
}

/**
 * @brief Coerces a given MLIR value to a 64-bit integer if possible, with special handling for constants.
 * @param builder The MLIR OpBuilder to use for creating new operations if coercion is needed.
 * @param loc The location to use for any new operations created during coercion.
 * @param value The MLIR value to coerce.
 * @param opName The name of the operation for error reporting purposes.
 * @param argName The name of the argument for error reporting purposes.
 * @return The coerced MLIR value as a 64-bit integer.
 * @throws std::runtime_error if the value cannot be coerced to a 64-bit integer, or if a floating-point constant is not
 * a whole number or is out of range.
 */

mlir::Value coerceValueToInt64(mlir::OpBuilder &builder, mlir::Location loc, mlir::Value value, llvm::StringRef opName,
                               llvm::StringRef argName) {
  auto intBitWidth = 64;
  if (value.getType().isSignlessInteger(intBitWidth)) {
    return value;
  }

  // Accept a non-I64 integer constant directly.
  if (auto constInt = value.getDefiningOp<mlir::arith::ConstantIntOp>()) {
    return mlir::arith::ConstantIntOp::create(builder, loc, constInt.value(), intBitWidth);
  }

  // Accept a floating-point constant only if it is a whole number.
  if (auto constFloat = value.getDefiningOp<mlir::arith::ConstantFloatOp>()) {
    double numericValue = constFloat.value().convertToDouble();

    if (!std::isfinite(numericValue)) {
      throw std::runtime_error(opName.str() + " requires " + argName.str() + " to be a finite integer literal");
    }

    if (std::trunc(numericValue) != numericValue) {
      throw std::runtime_error(opName.str() + " requires " + argName.str() + " to be an integer literal");
    }

    if (numericValue < static_cast<double>(std::numeric_limits<int64_t>::min()) ||
        numericValue > static_cast<double>(std::numeric_limits<int64_t>::max())) {
      throw std::runtime_error(opName.str() + " integer literal is out of range");
    }

    return mlir::arith::ConstantIntOp::create(builder, loc, static_cast<int64_t>(numericValue), intBitWidth);
  }

  if (mlir::isa<mlir::FloatType>(value.getType())) {
    return mlir::arith::FPToSIOp::create(builder, loc, builder.getI64Type(), value);
  }

  throw std::runtime_error(opName.str() + " requires " + argName.str() + ", it is an unsupported use case");
}

MLIRGen::MLIRGen(mlir::MLIRContext *context)
    : _context(context), _builder(_context), _scopedVariableTable(), _functionTable(), _sourceFile("Undefined") {
  enterScope("Global"); // Enter the global scope
}

MLIRGen::~MLIRGen() noexcept {
  exitScope(); // Exit the global scope
}

void MLIRGen::declareUserFunctions(mlir::ModuleOp module, ModuleNode *root) {
  spdlog::debug("Declaring user-defined functions in the MLIR module");
  _builder.setInsertionPointToStart(module.getBody());
  for (auto stmt : root->statements()) {
    if (auto funcNode = dynamic_cast<FunctionNode *>(stmt)) {
      spdlog::debug("Declaring function: {}", funcNode->name());
      std::vector<mlir::Type> funcArgTypes = getFunctionArgTypes(funcNode);
      std::vector<mlir::Type> funcResultTypes;
      if (funcNode->name() == "main") {
        if (funcNode->returnType() && *funcNode->returnType() != "int64") {
          throw std::runtime_error("main must return int64, got: " + *funcNode->returnType());
        }
        funcResultTypes.push_back(_builder.getI64Type());
      } else if (funcNode->returnType()) {
        funcResultTypes.push_back(getMLIRType(*funcNode->returnType()));
      }
      auto funcType = _builder.getFunctionType(funcArgTypes, funcResultTypes);
      auto funcOp = mlir::func::FuncOp::create(_builder, _builder.getUnknownLoc(), funcNode->name(), funcType);
      _functionTable[funcNode->name()] = [&, funcOp](mlir::Location loc, const std::vector<mlir::Value> &args) {
        auto callOp = mlir::func::CallOp::create(_builder, loc, funcOp, args);
        return callOp.getNumResults() > 0 ? callOp.getResult(0) : mlir::Value();
      };
    } else {
      spdlog::error("Unexpected statement type in AST: {}", stmt->toString());
    }
  }
}

std::vector<mlir::Type> MLIRGen::getFunctionArgTypes(FunctionNode *funcNode) {
  std::vector<mlir::Type> argTypes;
  for (const auto &[paramName, paramType] : funcNode->parameters()) {
    try {
      argTypes.push_back(getMLIRType(paramType));
    } catch (const std::runtime_error &) {
      throw std::runtime_error("Unsupported parameter type: " + paramType);
    }
  }
  return argTypes;
}

mlir::Type MLIRGen::getMLIRType(const std::string &typeName) {
  static const std::string kernelPrefix = "kernel<";
  if (typeName.starts_with(kernelPrefix) && typeName.ends_with('>')) {
    std::string dims = typeName.substr(kernelPrefix.size(), typeName.size() - kernelPrefix.size() - 1);
    auto commaPos = dims.find(',');
    if (commaPos != std::string::npos) {
      int rows = std::stoi(dims.substr(0, commaPos));
      int cols = std::stoi(dims.substr(commaPos + 1));
      return _builder.getType<KernelType>(rows, cols);
    }
  }

  std::unordered_map<std::string, mlir::Type> typeMap = {
      {"image", _builder.getType<ImageType>()},
      {"string", _builder.getType<StringType>()},
      {"float64", _builder.getF64Type()},
      {"int64", _builder.getI64Type()},
  };
  auto it = typeMap.find(typeName);
  if (it != typeMap.end()) {
    return it->second;
  }
  throw std::runtime_error("Unsupported type: " + typeName);
}

void MLIRGen::defineUserFunctions(mlir::ModuleOp module, ModuleNode *root) {
  spdlog::debug("Defining user-defined functions in the MLIR module");
  for (auto stmt : root->statements()) {
    if (auto funcNode = dynamic_cast<FunctionNode *>(stmt)) {
      auto funcOp = module.lookupSymbol<mlir::func::FuncOp>(funcNode->name());
      if (!funcOp) {
        throw std::runtime_error("Function not declared: " + funcNode->name());
      }
      spdlog::debug("Defining function: {}", funcNode->name());

      mlir::OpBuilder::InsertionGuard guard(_builder);
      _builder.setInsertionPointToStart(funcOp.addEntryBlock());

      enterScope(funcNode->name());

      int argIndex = 0;
      for (const auto &[paramName, paramType] : funcNode->parameters()) {
        (void)paramType; // Suppress unused variable warning
        auto argValue = funcOp.getArgument(argIndex);
        declareVariable(paramName, argValue);
        ++argIndex;
      }

      for (auto bodyStmt : funcNode->body()) {
        emitStatement(bodyStmt);
      }

      exitScope();

      auto *insertionBlock = _builder.getInsertionBlock();
      if (insertionBlock->empty() || !insertionBlock->back().hasTrait<mlir::OpTrait::IsTerminator>()) {
        if (funcNode->name() == "main") {
          auto zero = mlir::arith::ConstantIntOp::create(_builder, _builder.getUnknownLoc(), 0, 64);
          mlir::func::ReturnOp::create(_builder, _builder.getUnknownLoc(), mlir::ValueRange{zero});
        } else {
          mlir::func::ReturnOp::create(_builder, _builder.getUnknownLoc());
        }
      }
    } else {
      spdlog::error("Unexpected statement type in AST: {} -- parsing only FunctionNodes to emit code",
                    stmt->toString());
    }
  }
}

mlir::ModuleOp MLIRGen::generate(ModuleNode *root, const std::string &sourceFile) {
  _sourceFile = sourceFile;

  auto module = mlir::ModuleOp::create(_builder.getUnknownLoc());
  registerBuiltinFunctions();

  declareUserFunctions(module, root);
  defineUserFunctions(module, root);

  return module;
}

void MLIRGen::emitStatement(ASTNode *node) {
  if (auto assignment = dynamic_cast<AssignmentNode *>(node)) {
    emitAssignment(assignment);
  } else if (auto call = dynamic_cast<CallNode *>(node)) {
    emitCall(call);
  } else if (auto ifNode = dynamic_cast<IfNode *>(node)) {
    emitIf(ifNode);
  } else if (auto forNode = dynamic_cast<ForNode *>(node)) {
    emitFor(forNode);
  } else if (auto returnNode = dynamic_cast<ReturnNode *>(node)) {
    emitReturn(returnNode);
  } else {
    throw std::runtime_error("Unsupported statement type");
  }
}

void MLIRGen::emitReturn(ReturnNode *node) {
  spdlog::debug("Emitting MLIR for return statement: {}", node->toString());
  mlir::Value returnValue;
  if (node->returnValue()) {
    returnValue = emitExpression(node->returnValue());
  }
  mlir::Operation *insertionParent = _builder.getInsertionBlock()->getParentOp();
  auto enclosingFunc = mlir::dyn_cast<mlir::func::FuncOp>(insertionParent);
  if (!enclosingFunc) {
    enclosingFunc = insertionParent->getParentOfType<mlir::func::FuncOp>();
  }
  if (!enclosingFunc) {
    throw std::runtime_error("return statement used outside of a function");
  }
  if (insertionParent != enclosingFunc.getOperation()) {
    throw std::runtime_error("return statements inside if/for blocks are not yet supported; "
                             "'return' must be a top-level statement of the function body");
  }
  if (returnValue && enclosingFunc.getName() == "main") {
    returnValue = coerceValueToInt64(_builder, _builder.getUnknownLoc(), returnValue, "main", "return value");
  }
  mlir::func::ReturnOp::create(_builder, _builder.getUnknownLoc(), returnValue);
}

mlir::Value MLIRGen::emitKernel(KernelNode *node) {
  spdlog::debug("Emitting MLIR for kernel: {}", node->toString());

  size_t rows = node->rows().size();
  size_t cols = rows > 0 ? node->rows()[0].size() : 0;

  if (rows == 0 || cols == 0) {
    throw std::runtime_error("Empty kernel is not allowed");
  }

  std::vector<double> flatValues;
  flatValues.reserve(rows * cols);
  for (const auto &row : node->rows()) {
    flatValues.insert(flatValues.end(), row.begin(), row.end());
  }

  auto tensorType =
      mlir::RankedTensorType::get({static_cast<int64_t>(rows), static_cast<int64_t>(cols)}, _builder.getF64Type());

  auto valuesAttr = mlir::DenseElementsAttr::get(tensorType, llvm::ArrayRef<double>(flatValues));

  auto resultType = KernelType::get(_context, static_cast<int>(rows), static_cast<int>(cols));

  auto op = KernelConstOp::create(_builder, _builder.getUnknownLoc(), resultType, valuesAttr);

  return op.getResult();
}

mlir::Value MLIRGen::emitExpression(ASTNode *node) {
  if (auto call = dynamic_cast<CallNode *>(node)) {
    return emitCall(call);
  } else if (auto var = dynamic_cast<VariableNode *>(node)) {
    return emitVariable(var);
  } else if (auto str = dynamic_cast<StringNode *>(node)) {
    return emitString(str);
  } else if (auto num = dynamic_cast<NumberNode *>(node)) {
    return emitNumber(num);
  } else if (auto binaryOp = dynamic_cast<BinaryOpNode *>(node)) {
    return emitBinaryOp(binaryOp);
  } else if (auto kernel = dynamic_cast<KernelNode *>(node)) {
    return emitKernel(kernel);
  } else {
    throw std::runtime_error("Unsupported expression type");
  }
}

Result<mlir::Value> MLIRGen::lookupVariable(const std::string &name) const {
  for (auto it = _scopedVariableTable.rbegin(); it != _scopedVariableTable.rend(); ++it) {
    const auto &scope = it->second;
    auto found = scope.find(name);
    if (found != scope.end()) {
      return found->second;
    }
  }
  return std::unexpected(CompileError{"Undefined variable: " + name});
}

void MLIRGen::declareVariable(const std::string &varName, mlir::Value value) {
  if (_scopedVariableTable.empty()) {
    _scopedVariableTable.emplace_back();
  }
  auto &currentScope = _scopedVariableTable.back();
  auto &scopeName = currentScope.first;
  auto &scope = currentScope.second;
  spdlog::debug("Declaring variable: {} for scope: {}", varName, scopeName);
  scope[varName] = value;
}

void MLIRGen::enterScope(const std::string &name) {
  spdlog::debug("Entering scope: {}", name);
  _scopedVariableTable.emplace_back(name, VariableTable());
}

void MLIRGen::exitScope() noexcept {
  if (!_scopedVariableTable.empty()) {
    _scopedVariableTable.pop_back();
  } else {
    spdlog::warn("Attempted to exit scope, but no scopes are currently active.");
  }
}

/**
 * img = load_image("input.png")
 * ^ lhs
 * %0 = load_image("input.png")
 * ^ rhs
 *
 * lhs is the variable name
 * rhs is the SSA value returned from the expression
 */
mlir::Value MLIRGen::emitAssignment(AssignmentNode *node) {
  spdlog::debug("Emitting MLIR for assignment: {}", node->toString());
  auto rhs = emitExpression(node->rhs());
  auto varName = node->lhs()->name();

  auto var = lookupVariable(varName);
  if (var) {
    throw std::runtime_error("Variable already exists in the current scope and is immutable: " + varName);
  }
  declareVariable(varName, rhs);
  return rhs;
}

mlir::Value MLIRGen::emitCall(CallNode *node) {
  spdlog::debug("Emitting MLIR for call: {}", node->toString());
  std::vector<mlir::Value> args;
  for (auto arg : node->arguments()) {
    args.push_back(emitExpression(arg));
  }
  auto op = emitCallExpression(node, args);
  return op;
}

mlir::Value MLIRGen::emitVariable(VariableNode *node) {
  spdlog::debug("Emitting MLIR for variable: {}", node->toString());
  auto var = lookupVariable(node->name());
  if (var) {
    return var.value();
  } else {
    spdlog::error("lookupVariable failed with error message {}", var.error().message());
    spdlog::error("Undefined variable: {}", node->name());
  }
  throw std::runtime_error("Undefined variable: " + node->name());
}

mlir::Value MLIRGen::emitString(StringNode *node) {
  spdlog::debug("Emitting MLIR for string: {}", node->toString());
  auto stringType = _builder.getType<StringType>();
  auto valueAttr = mlir::StringAttr::get(_context, node->value());
  auto someLocation = mlir::FileLineColLoc::get(_context, "source.pic", 0, 0); // Placeholder location
  return StringConstOp::create(_builder, someLocation, stringType, valueAttr);
}

mlir::Value MLIRGen::emitNumber(NumberNode *node) {
  spdlog::debug("Emitting MLIR for number: {}", node->toString());
  return mlir::arith::ConstantFloatOp::create(_builder, _builder.getUnknownLoc(), _builder.getF64Type(),
                                              llvm::APFloat(node->value()));
}

void MLIRGen::registerBuiltinFunctions() {
  _functionTable["load_image"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto imageType = _builder.getType<ImageType>();
    auto filename = args[0];
    auto callOp = LoadImageOp::create(_builder, loc, imageType, filename);
    return callOp.getResult();
  };
  _functionTable["save_image"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto &inputImage = args[0];
    auto &filename = args[1];
    SaveImageOp::create(_builder, loc, inputImage, filename);
    return mlir::Value(); // Return an empty value for void functions
  };
  _functionTable["show_image"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto &inputImage = args[0];
    ShowImageOp::create(_builder, loc, inputImage);
    return mlir::Value(); // Return an empty value for void functions
  };
  _functionTable["brightness"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto &inputImage = args[0];
    auto brightnessValue = coerceValueToInt64(_builder, loc, args[1], "brightness", "value");
    auto callOp = BrightnessOp::create(_builder, loc, inputImage.getType(), inputImage, brightnessValue);
    return callOp.getResult();
  };
  _functionTable["invert"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto &inputImage = args[0];
    auto callOp = InvertOp::create(_builder, loc, inputImage.getType(), inputImage);
    return callOp.getResult();
  };
  _functionTable["convolution"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto &inputImage = args[0];
    auto &kernel = args[1];
    auto callOp = ConvolutionOp::create(_builder, loc, inputImage.getType(), inputImage, kernel);
    return callOp.getResult();
  };
  _functionTable["sharpen"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto &inputImage = args[0];
    auto strengthValue = coerceValueToInt64(_builder, loc, args[1], "sharpen", "strength");
    auto callOp = SharpenOp::create(_builder, loc, inputImage.getType(), inputImage, strengthValue);
    return callOp.getResult();
  };
  _functionTable["box_blur"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto &inputImage = args[0];
    auto radiusValue = coerceValueToInt64(_builder, loc, args[1], "box_blur", "radius");
    auto callOp = BoxBlurOp::create(_builder, loc, inputImage.getType(), inputImage, radiusValue);
    return callOp.getResult();
  };
  _functionTable["gaussian_blur"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto &inputImage = args[0];
    auto radiusValue = coerceValueToInt64(_builder, loc, args[1], "gaussian_blur", "radius");
    auto callOp = GaussianBlurOp::create(_builder, loc, inputImage.getType(), inputImage, radiusValue);
    return callOp.getResult();
  };
  _functionTable["edge_detect"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto &inputImage = args[0];
    auto callOp = EdgeDetectOp::create(_builder, loc, inputImage.getType(), inputImage);
    return callOp.getResult();
  };
  _functionTable["emboss"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto &inputImage = args[0];
    auto callOp = EmbossOp::create(_builder, loc, inputImage.getType(), inputImage);
    return callOp.getResult();
  };
  _functionTable["rotate"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto &inputImage = args[0];
    auto angle = coerceValueToInt64(_builder, loc, args[1], "rotate", "angle");
    auto callOp = RotateOp::create(_builder, loc, inputImage.getType(), inputImage, angle);
    return callOp.getResult();
  };
  _functionTable["crop"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto &inputImage = args[0];
    auto x = coerceValueToInt64(_builder, loc, args[1], "crop", "x");
    auto y = coerceValueToInt64(_builder, loc, args[2], "crop", "y");
    auto width = coerceValueToInt64(_builder, loc, args[3], "crop", "width");
    auto height = coerceValueToInt64(_builder, loc, args[4], "crop", "height");
    auto callOp = CropOp::create(_builder, loc, inputImage.getType(), inputImage, x, y, width, height);
    return callOp.getResult();
  };
  _functionTable["diff"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto &inputImage1 = args[0];
    auto &inputImage2 = args[1];
    auto callOp = DiffOp::create(_builder, loc, inputImage1.getType(), inputImage1, inputImage2);
    return callOp.getResult();
  };
  _functionTable["dilate"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto &inputImage = args[0];
    auto radius = coerceValueToInt64(_builder, loc, args[1], "dilate", "radius");
    auto callOp = DilateOp::create(_builder, loc, inputImage.getType(), inputImage, radius);
    return callOp.getResult();
  };
  _functionTable["erode"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto &inputImage = args[0];
    auto radius = coerceValueToInt64(_builder, loc, args[1], "erode", "radius");
    auto callOp = ErodeOp::create(_builder, loc, inputImage.getType(), inputImage, radius);
    return callOp.getResult();
  };
  _functionTable["blend"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto &inputImage1 = args[0];
    auto &inputImage2 = args[1];
    auto &weight = args[2];
    auto callOp = BlendOp::create(_builder, loc, inputImage1.getType(), inputImage1, inputImage2, weight);
    return callOp.getResult();
  };
  _functionTable["read_number"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto resultType = _builder.getType<mlir::Float64Type>();
    auto &prompt = args[0];
    auto callOp = ReadNumberOp::create(_builder, loc, resultType, prompt);
    return callOp.getResult();
  };
  _functionTable["read_string"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto resultType = _builder.getType<StringType>();
    auto &prompt = args[0];
    auto callOp = ReadStringOp::create(_builder, loc, resultType, prompt);
    return callOp.getResult();
  };
  _functionTable["print"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    auto &fmt = args[0];
    llvm::ArrayRef<mlir::Value> variadicArgs(args.data() + 1, args.size() - 1);

    PrintOp::create(_builder, loc, fmt, variadicArgs);
    return mlir::Value(); // Return an empty value for void functions
  };

  _functionTable["sqrt"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    if (args.size() != 1) {
      throw std::runtime_error("sqrt expects 1 argument");
    }

    auto &arg = args[0];

    // Optional: Ensure it's a float or can be treated as one
    if (!mlir::isa<mlir::FloatType>(arg.getType())) {
      throw std::runtime_error("sqrt expects a floating-point argument");
    }

    auto callOp = mlir::math::SqrtOp::create(_builder, loc, arg);
    return callOp.getResult();
  };

  _functionTable["pow"] = [&](mlir::Location loc, const std::vector<mlir::Value> &args) {
    if (args.size() != 2) {
      throw std::runtime_error("pow expects 2 arguments");
    }
    auto &base = args[0];
    auto &exp = args[1];
    auto callOp = mlir::math::PowFOp::create(_builder, loc, base, exp);
    return callOp.getResult();
  };
}

mlir::Value MLIRGen::emitCallExpression(CallNode *node, const std::vector<mlir::Value> &args) {
  const auto &name = node->callee();
  mlir::Location loc = _builder.getUnknownLoc();

  auto expectedArgCount = node->arguments().size();
  if (args.size() != expectedArgCount) {
    // TODO: replace with Result<T> and proper error handling, more info on mismatch
    throw std::runtime_error("Function call argument count mismatch for function: " + name);
  }

  if (auto it = _functionTable.find(name); it != _functionTable.end()) {
    auto funcOpResult = it->second(loc, args);
    return funcOpResult;
  } else {
    // TODO: replace with Result<T> and proper error handling, more info
    throw std::runtime_error("Unknown function: " + name);
  }
}

void MLIRGen::emitIf(IfNode *node) {
  spdlog::debug("Emitting MLIR for if statement");
  mlir::Value cond = emitExpression(node->condition());
  auto loc = _builder.getUnknownLoc();

  if (!cond.getType().isInteger(1)) {
    auto zero = mlir::arith::ConstantFloatOp::create(_builder, loc, _builder.getF64Type(), llvm::APFloat(0.0));
    cond = mlir::arith::CmpFOp::create(_builder, loc, mlir::arith::CmpFPredicate::UNE, cond, zero);
  }

  bool hasElse = !node->elseBody().empty();

  mlir::OperationState state(loc, mlir::scf::IfOp::getOperationName());
  mlir::scf::IfOp::build(_builder, state, cond, /*withElseRegion=*/hasElse);

  auto ifInst = llvm::cast<mlir::scf::IfOp>(_builder.create(state));

  mlir::Region &thenRegion = ifInst.getThenRegion();
  if (thenRegion.empty()) {
    thenRegion.emplaceBlock();
  }
  auto *thenBlock = &thenRegion.front();

  _builder.setInsertionPointToStart(thenBlock);
  enterScope("IfBlock");
  for (const auto &stmt : node->body()) {
    emitStatement(stmt);
  }
  exitScope();

  if (thenBlock->empty() || !thenBlock->back().hasTrait<mlir::OpTrait::IsTerminator>()) {
    mlir::scf::YieldOp::create(_builder, loc);
  }

  // --- Populate Else Region (if it exists) ---
  if (hasElse) {
    mlir::Region &elseRegion = ifInst.getElseRegion();
    if (elseRegion.empty()) {
      elseRegion.emplaceBlock();
    }
    auto *elseBlock = &elseRegion.front();

    _builder.setInsertionPointToStart(elseBlock);
    enterScope("ElseBlock");
    for (const auto &stmt : node->elseBody()) {
      emitStatement(stmt);
    }
    exitScope();

    if (elseBlock->empty() || !elseBlock->back().hasTrait<mlir::OpTrait::IsTerminator>()) {
      mlir::scf::YieldOp::create(_builder, loc);
    }
  }

  _builder.setInsertionPointAfter(ifInst);
}

void MLIRGen::emitFor(ForNode *node) {
  spdlog::debug("Emitting MLIR for for-loop: {}", node->varName());
  auto loc = _builder.getUnknownLoc();

  mlir::Value lbVal = emitExpression(node->lowerBound());
  mlir::Value ubVal = emitExpression(node->upperBound());
  mlir::Value stepVal = emitExpression(node->step());

  auto toIndex = [&](mlir::Value val) -> mlir::Value {
    if (val.getType().isIndex())
      return val;
    if (mlir::isa<mlir::FloatType>(val.getType())) {
      auto i64Val = mlir::arith::FPToSIOp::create(_builder, loc, _builder.getI64Type(), val);
      return mlir::arith::IndexCastOp::create(_builder, loc, _builder.getIndexType(), i64Val);
    }
    if (val.getType().isInteger()) {
      return mlir::arith::IndexCastOp::create(_builder, loc, _builder.getIndexType(), val);
    }
    throw std::runtime_error("Unsupported type for loop bounds/step");
  };

  mlir::Value lbIndex = toIndex(lbVal);
  mlir::Value ubIndex = toIndex(ubVal);
  mlir::Value stepIndex = toIndex(stepVal);

  auto forOp = mlir::scf::ForOp::create(_builder, loc, lbIndex, ubIndex, stepIndex);

  mlir::Region &region = forOp.getRegion();
  auto *bodyBlock = &region.front();

  _builder.setInsertionPointToStart(bodyBlock);
  enterScope("ForLoopBlock");

  mlir::Value ivIndex = forOp.getInductionVar();
  auto ivI64 = mlir::arith::IndexCastOp::create(_builder, loc, _builder.getI64Type(), ivIndex);
  mlir::Value ivfloat64 = mlir::arith::SIToFPOp::create(_builder, loc, _builder.getF64Type(), ivI64);

  declareVariable(node->varName(), ivfloat64);

  for (const auto &stmt : node->body()) {
    emitStatement(stmt.get());
  }

  exitScope();

  if (bodyBlock->empty() || !bodyBlock->back().hasTrait<mlir::OpTrait::IsTerminator>()) {
    mlir::scf::YieldOp::create(_builder, loc);
  }

  _builder.setInsertionPointAfter(forOp);
}

mlir::Value MLIRGen::emitBinaryOp(BinaryOpNode *node) {
  spdlog::debug("Emitting MLIR for binary operation: {}", node->toString());
  mlir::Value lhs = emitExpression(node->lhs());
  mlir::Value rhs = emitExpression(node->rhs());

  auto loc = _builder.getUnknownLoc();
  BinaryOperatorType opType = getBinaryOpType(node->op());

  switch (opType) {
  case BinaryOperatorType::Add:
    return mlir::arith::AddFOp::create(_builder, loc, lhs, rhs);
  case BinaryOperatorType::Sub:
    return mlir::arith::SubFOp::create(_builder, loc, lhs, rhs);
  case BinaryOperatorType::Mul:
    return mlir::arith::MulFOp::create(_builder, loc, lhs, rhs);
  case BinaryOperatorType::Div:
    return mlir::arith::DivFOp::create(_builder, loc, lhs, rhs);
  case BinaryOperatorType::Equal:
    return mlir::arith::CmpFOp::create(_builder, loc, mlir::arith::CmpFPredicate::OEQ, lhs, rhs);
  case BinaryOperatorType::NotEqual:
    return mlir::arith::CmpFOp::create(_builder, loc, mlir::arith::CmpFPredicate::ONE, lhs, rhs);
  case BinaryOperatorType::LessThan:
    return mlir::arith::CmpFOp::create(_builder, loc, mlir::arith::CmpFPredicate::OLT, lhs, rhs);
  case BinaryOperatorType::LessEqual:
    return mlir::arith::CmpFOp::create(_builder, loc, mlir::arith::CmpFPredicate::OLE, lhs, rhs);
  case BinaryOperatorType::GreaterThan:
    return mlir::arith::CmpFOp::create(_builder, loc, mlir::arith::CmpFPredicate::OGT, lhs, rhs);
  case BinaryOperatorType::GreaterEqual:
    return mlir::arith::CmpFOp::create(_builder, loc, mlir::arith::CmpFPredicate::OGE, lhs, rhs);
  }

  throw std::runtime_error("Unhandled binary operator type");
}

} // namespace picceler
