#include "duckdb/optimizer/min_max_dynamic_filter.hpp"

#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/common/enums/order_type.hpp"
#include "duckdb/execution/operator/join/join_filter_pushdown.hpp"
#include "duckdb/function/lambda_functions.hpp"
#include "duckdb/function/scalar/compressed_materialization_utils.hpp"
#include "duckdb/function/window_function_decl.hpp"
#include "duckdb/optimizer/join_filter_pushdown_optimizer.hpp"
#include "duckdb/optimizer/topn_optimizer.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/storage/table/row_group_order_options.hpp"

namespace duckdb {

namespace {

bool IsSupportedDynamicFilterType(const LogicalType &type) {
	if (type.HasAlias()) {
		return false;
	}
	switch (type.id()) {
	case LogicalTypeId::TINYINT:
	case LogicalTypeId::SMALLINT:
	case LogicalTypeId::INTEGER:
	case LogicalTypeId::BIGINT:
	case LogicalTypeId::UTINYINT:
	case LogicalTypeId::USMALLINT:
	case LogicalTypeId::UINTEGER:
	case LogicalTypeId::UBIGINT:
	case LogicalTypeId::HUGEINT:
	case LogicalTypeId::UHUGEINT:
	case LogicalTypeId::FLOAT:
	case LogicalTypeId::DOUBLE:
	case LogicalTypeId::DATE:
	case LogicalTypeId::TIME:
	case LogicalTypeId::TIME_NS:
	case LogicalTypeId::TIMESTAMP_SEC:
	case LogicalTypeId::TIMESTAMP_MS:
	case LogicalTypeId::TIMESTAMP:
	case LogicalTypeId::TIMESTAMP_NS:
	case LogicalTypeId::TIMESTAMP_TZ:
	case LogicalTypeId::TIMESTAMP_TZ_NS:
		return true;
	case LogicalTypeId::DECIMAL:
		return TypeIsNumeric(type.InternalType());
	case LogicalTypeId::VARCHAR:
		return StringType::GetCollation(type).empty();
	default:
		return false;
	}
}

bool ExpressionCanThrow(const Expression &expr) {
	if (!expr.CanThrow()) {
		return false;
	}
	switch (expr.GetExpressionClass()) {
	case ExpressionClass::BOUND_FUNCTION: {
		const auto &func = expr.Cast<BoundFunctionExpression>();
		if (CMUtils::GetExpressionType(func) == CMExpressionType::NONE &&
		    func.Function().GetErrorMode() == FunctionErrors::CAN_THROW_RUNTIME_ERROR) {
			return true;
		}
		if (func.Function().HasBindLambdaCallback() && func.BindInfo()) {
			const auto lambda_expr = func.BindInfo()->Cast<LambdaFunctionData>().GetLambdaExpression();
			if (lambda_expr && ExpressionCanThrow(*lambda_expr)) {
				return true;
			}
		}
		break;
	}
	case ExpressionClass::BOUND_AGGREGATE: {
		const auto &aggr = expr.Cast<BoundAggregateExpression>();
		if (aggr.Function().GetErrorMode() == FunctionErrors::CAN_THROW_RUNTIME_ERROR) {
			return true;
		}
		break;
	}
	case ExpressionClass::BOUND_WINDOW: {
		const auto &window = expr.Cast<BoundWindowExpression>();
		const auto errors = window.AggregateFunction() ? window.AggregateFunction()->GetErrorMode()
		                                               : window.WindowFunction()->GetErrorMode();
		if (errors == FunctionErrors::CAN_THROW_RUNTIME_ERROR) {
			return true;
		}
		break;
	}
	default:
		break;
	}
	bool child_can_throw = false;
	ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
		if (!child_can_throw && ExpressionCanThrow(child)) {
			child_can_throw = true;
		}
	});
	return child_can_throw;
}

bool SubtreeCanSkipRows(const LogicalOperator &op) {
	if (op.HasLocalSideEffects()) {
		return false;
	}
	switch (op.type) {
	case LogicalOperatorType::LOGICAL_INSERT:
	case LogicalOperatorType::LOGICAL_DELETE:
	case LogicalOperatorType::LOGICAL_UPDATE:
	case LogicalOperatorType::LOGICAL_MERGE_INTO:
		return false;
	case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		if (op.Cast<LogicalComparisonJoin>().join_type == JoinType::SINGLE) {
			return false;
		}
		break;
	case LogicalOperatorType::LOGICAL_GET: {
		const auto &get = op.Cast<LogicalGet>();
		if (get.function.stability == FunctionStability::VOLATILE) {
			return false;
		}
		bool filters_safe = true;
		get.table_filters.VisitFilters([&](const TableFilter &table_filter, array_ptr<const ProjectionIndex>) {
			const auto &filter = ExpressionFilter::GetExpressionFilter(table_filter, "MinMaxDynamicFilter");
			if (ExpressionFilter::IsPruningOnlyExpression(*filter.expr)) {
				return;
			}
			if (ExpressionCanThrow(*filter.expr) || filter.expr->IsVolatile()) {
				filters_safe = false;
			}
		});
		if (!filters_safe) {
			return false;
		}
		break;
	}
	default:
		break;
	}
	bool expressions_safe = true;
	LogicalOperatorVisitor::EnumerateExpressions(op, [&](const unique_ptr<Expression> *expr) {
		if (ExpressionCanThrow(**expr) || (*expr)->IsVolatile()) {
			expressions_safe = false;
		}
	});
	if (!expressions_safe) {
		return false;
	}
	for (const auto &child : op.children) {
		if (!SubtreeCanSkipRows(*child)) {
			return false;
		}
	}
	return true;
}

} // namespace

MinMaxDynamicFilter::MinMaxDynamicFilter(ClientContext &context_p) : context(context_p) {
}

void MinMaxDynamicFilter::Optimize(LogicalOperator &op) {
	VisitOperator(op, op.CTEContainsDML());
}

void MinMaxDynamicFilter::VisitOperator(LogicalOperator &op, bool cte_contains_dml) {
	if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
		TryOptimizeAggregate(op.Cast<LogicalAggregate>(), cte_contains_dml);
	}
	for (auto &child : op.children) {
		VisitOperator(*child, cte_contains_dml);
	}
}

void MinMaxDynamicFilter::TryOptimizeAggregate(LogicalAggregate &op, bool cte_contains_dml) {
	if (op.dynamic_filter) {
		return;
	}
	if (!op.groups.empty() || op.grouping_sets.size() > 1 || !op.grouping_functions.empty()) {
		return;
	}
	if (op.expressions.size() != 1 || op.children.size() != 1) {
		return;
	}
	if (op.expressions[0]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
		return;
	}
	auto &aggr = op.expressions[0]->Cast<BoundAggregateExpression>();
	if (aggr.IsDistinct() || aggr.GetOrderBys() || aggr.StateExportMode() == AggregateStateExportMode::STATE_EXPORT) {
		return;
	}
	const auto &func_name = aggr.Function().GetName();
	const bool is_min = func_name == "min";
	const bool is_max = func_name == "max";
	if ((!is_min && !is_max) || aggr.GetChildren().size() != 1) {
		return;
	}
	if (aggr.IsVolatile() || aggr.CanThrow()) {
		return;
	}
	if (aggr.GetFilter() && (aggr.GetFilter()->IsVolatile() || ExpressionCanThrow(*aggr.GetFilter()))) {
		return;
	}
	const auto &child_expr = *aggr.GetChildren()[0];
	if (child_expr.GetExpressionType() != ExpressionType::BOUND_COLUMN_REF) {
		return;
	}
	const auto &colref = child_expr.Cast<BoundColumnRefExpression>();
	if (colref.Depth() != 0) {
		return;
	}
	const auto &type = child_expr.GetReturnType();
	if (!IsSupportedDynamicFilterType(type)) {
		return;
	}
	if (!SubtreeCanSkipRows(*op.children[0])) {
		return;
	}

	const auto comparison_type = is_min ? ExpressionType::COMPARE_LESSTHAN : ExpressionType::COMPARE_GREATERTHAN;
	auto filter_data =
	    TopN::PushDynamicFilterIntoScans(context, *op.children[0], colref.Binding(), type, false, comparison_type);
	if (!filter_data) {
		return;
	}
	op.dynamic_filter = std::move(filter_data);

	if (!cte_contains_dml) {
		TrySetScanOrder(op, colref.Binding(), is_min);
	}
}

void MinMaxDynamicFilter::TrySetScanOrder(LogicalAggregate &op, ColumnBinding binding, bool is_min) {
	reference<LogicalOperator> current_op = *op.children[0];
	while (!current_op.get().children.empty()) {
		if (current_op.get().children.size() > 1) {
			return;
		}
		switch (current_op.get().type) {
		case LogicalOperatorType::LOGICAL_LIMIT:
		case LogicalOperatorType::LOGICAL_TOP_N:
		case LogicalOperatorType::LOGICAL_SAMPLE:
			return;
		default:
			break;
		}
		current_op = *current_op.get().children[0];
	}

	JoinFilterPushdownBinding column;
	column.probe_column_index = binding;
	vector<JoinFilterPushdownBinding> columns;
	columns.push_back(std::move(column));
	vector<PushdownFilterTarget> pushdown_targets;
	JoinFilterPushdownOptimizer::GetPushdownFilterTargets(*op.children[0], columns, pushdown_targets);
	if (pushdown_targets.size() != 1 || pushdown_targets[0].columns.size() != 1) {
		return;
	}

	const auto &pushed_column = pushdown_targets[0].columns[0];
	if (!RuntimeFilterCastUtil::PreservesStorageOrdering(pushed_column)) {
		return;
	}
	auto &logical_get = pushdown_targets[0].get;
	if (!logical_get.function.set_scan_order || logical_get.row_group_order_options) {
		return;
	}
	const auto column_index = logical_get.GetColumnIndex(pushed_column.probe_column_index);
	StorageIndex storage_index;
	if (!logical_get.TryGetStorageIndex(column_index, storage_index)) {
		return;
	}
	if (!IsSupportedDynamicFilterType(pushed_column.storage_type)) {
		return;
	}

	const auto order_by = is_min ? OrderByStatistics::MIN : OrderByStatistics::MAX;
	const auto order_type = is_min ? OrderType::ASCENDING : OrderType::DESCENDING;
	const auto column_type = pushed_column.storage_type.id() == LogicalTypeId::VARCHAR ? OrderByColumnType::STRING
	                                                                                   : OrderByColumnType::NUMERIC;
	logical_get.SetScanOrder(
	    make_uniq<RowGroupOrderOptions>(storage_index, order_by, order_type, OrderByNullType::NULLS_LAST, column_type));
}

} // namespace duckdb
