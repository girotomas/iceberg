/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */
package org.apache.iceberg.parquet;

import java.nio.ByteBuffer;
import java.util.Collection;
import java.util.Comparator;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;
import java.util.stream.Collectors;
import org.apache.iceberg.Schema;
import org.apache.iceberg.expressions.Binder;
import org.apache.iceberg.expressions.Bound;
import org.apache.iceberg.expressions.BoundExtract;
import org.apache.iceberg.expressions.BoundPredicate;
import org.apache.iceberg.expressions.BoundReference;
import org.apache.iceberg.expressions.Expression;
import org.apache.iceberg.expressions.ExpressionVisitors;
import org.apache.iceberg.expressions.ExpressionVisitors.BoundExpressionVisitor;
import org.apache.iceberg.expressions.Expressions;
import org.apache.iceberg.expressions.Literal;
import org.apache.iceberg.relocated.com.google.common.collect.Maps;
import org.apache.iceberg.types.Comparators;
import org.apache.iceberg.types.Type;
import org.apache.iceberg.types.Types;
import org.apache.iceberg.types.Types.StructType;
import org.apache.iceberg.util.BinaryUtil;
import org.apache.parquet.column.statistics.Statistics;
import org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.parquet.hadoop.metadata.ColumnChunkMetaData;
import org.apache.parquet.hadoop.metadata.ColumnPath;
import org.apache.parquet.io.api.Binary;
import org.apache.parquet.schema.MessageType;
import org.apache.parquet.schema.PrimitiveType;

public class ParquetMetricsRowGroupFilter {
  private static final int IN_PREDICATE_LIMIT = 200;

  private final Schema schema;
  private final Expression expr;
  private final boolean hasExtractPredicates;

  public ParquetMetricsRowGroupFilter(Schema schema, Expression unbound) {
    this(schema, unbound, true);
  }

  public ParquetMetricsRowGroupFilter(Schema schema, Expression unbound, boolean caseSensitive) {
    this.schema = schema;
    StructType struct = schema.asStruct();
    this.expr = Binder.bind(struct, Expressions.rewriteNot(unbound), caseSensitive);
    this.hasExtractPredicates = hasExtractPredicates(expr);
  }

  private static boolean hasExtractPredicates(Expression expr) {
    return ExpressionVisitors.visit(expr, ExtractPredicateFinder.INSTANCE);
  }

  /** Finds whether an expression contains a variant extract term. */
  private static final class ExtractPredicateFinder extends BoundExpressionVisitor<Boolean> {
    private static final ExtractPredicateFinder INSTANCE = new ExtractPredicateFinder();

    @Override
    public Boolean alwaysTrue() {
      return false;
    }

    @Override
    public Boolean alwaysFalse() {
      return false;
    }

    @Override
    public Boolean not(Boolean result) {
      return result;
    }

    @Override
    public Boolean and(Boolean leftResult, Boolean rightResult) {
      return leftResult || rightResult;
    }

    @Override
    public Boolean or(Boolean leftResult, Boolean rightResult) {
      return leftResult || rightResult;
    }

    @Override
    public <T> Boolean predicate(BoundPredicate<T> pred) {
      return pred.term() instanceof BoundExtract;
    }
  }

  /**
   * Test whether the file may contain records that match the expression.
   *
   * @param fileSchema schema for the Parquet file
   * @param rowGroup metadata for a row group
   * @return false if the file cannot contain rows that match the expression, true otherwise.
   */
  public boolean shouldRead(MessageType fileSchema, BlockMetaData rowGroup) {
    return new MetricsEvalVisitor().eval(fileSchema, rowGroup);
  }

  private static final boolean ROWS_MIGHT_MATCH = true;
  private static final boolean ROWS_CANNOT_MATCH = false;

  private class MetricsEvalVisitor extends BoundExpressionVisitor<Boolean> {
    private Map<Integer, Statistics<?>> stats = null;
    private Map<Integer, Long> valueCounts = null;
    private Map<Integer, Function<Object, Object>> conversions = null;

    private MessageType parquetSchema = null;
    private Map<ColumnPath, ColumnChunkMetaData> columnsByPath = null;

    private boolean eval(MessageType fileSchema, BlockMetaData rowGroup) {
      if (rowGroup.getRowCount() <= 0) {
        return ROWS_CANNOT_MATCH;
      }

      this.parquetSchema = fileSchema;
      this.columnsByPath =
          hasExtractPredicates
              ? Maps.newHashMapWithExpectedSize(rowGroup.getColumns().size())
              : null;

      int columnCount = rowGroup.getColumns().size();
      this.stats = Maps.newHashMapWithExpectedSize(columnCount);
      this.valueCounts = Maps.newHashMapWithExpectedSize(columnCount);
      this.conversions = Maps.newHashMapWithExpectedSize(columnCount);
      for (ColumnChunkMetaData col : rowGroup.getColumns()) {
        if (columnsByPath != null) {
          columnsByPath.put(col.getPath(), col);
        }

        PrimitiveType colType = fileSchema.getType(col.getPath().toArray()).asPrimitiveType();
        if (colType.getId() != null) {
          int id = colType.getId().intValue();
          Type icebergType = schema.findType(id);
          stats.put(id, col.getStatistics());
          valueCounts.put(id, col.getValueCount());
          conversions.put(id, ParquetConversions.converterFromParquet(colType, icebergType));
        }
      }

      return ExpressionVisitors.visitEvaluator(expr, this);
    }

    @Override
    public Boolean alwaysTrue() {
      return ROWS_MIGHT_MATCH; // all rows match
    }

    @Override
    public Boolean alwaysFalse() {
      return ROWS_CANNOT_MATCH; // all rows fail
    }

    @Override
    public Boolean not(Boolean result) {
      return !result;
    }

    @Override
    public Boolean and(Boolean leftResult, Boolean rightResult) {
      return leftResult && rightResult;
    }

    @Override
    public Boolean or(Boolean leftResult, Boolean rightResult) {
      return leftResult || rightResult;
    }

    @Override
    @SuppressWarnings("unchecked")
    public <T> Boolean predicate(BoundPredicate<T> pred) {
      if (pred.term() instanceof BoundExtract) {
        return evalExtract(pred, (BoundExtract<T>) pred.term());
      }

      if (pred.term() instanceof BoundReference) {
        int id = ((BoundReference<T>) pred.term()).fieldId();
        Types.NestedField field = schema.findField(id);
        if (field != null && field.initialDefault() != null && !valueCounts.containsKey(id)) {
          boolean matchesDefault = pred.test((T) field.initialDefault());

          // A nested field also reads as null whenever any ancestor struct is null, so its value
          // is either the default (all ancestors present) or null.
          boolean isNestedField = schema.asStruct().field(id) == null;
          if (isNestedField) {
            return matchesDefault || matchesNull(pred);
          }

          return matchesDefault ? ROWS_MIGHT_MATCH : ROWS_CANNOT_MATCH;
        }
      }

      return super.predicate(pred);
    }

    private <T> boolean matchesNull(BoundPredicate<T> pred) {
      // The existing handlers treat a column missing from the file as null.
      return super.predicate(pred);
    }

    /**
     * Evaluate a predicate on a variant path using the statistics of the column that stores the
     * shredded values for the path.
     *
     * <p>Returns that the row group might match unless the path is shredded in this file and the
     * statistics of the shredded column can prove that no row matches.
     */
    private <T> boolean evalExtract(BoundPredicate<T> pred, BoundExtract<T> extract) {
      ShreddedColumn column = shreddedColumn(extract);
      if (column == null) {
        return ROWS_MIGHT_MATCH;
      }

      Boolean nullResult = evalExtractNullPredicate(pred, column);
      if (nullResult != null) {
        return nullResult;
      }

      Statistics<?> colStats = column.stats();
      if (allNulls(colStats, column.valueCount())) {
        // all extracted values are null, so value predicates cannot match
        return ROWS_CANNOT_MATCH;
      }

      if (minMaxUndefined(colStats)) {
        return ROWS_MIGHT_MATCH;
      }

      if (!ParquetVariantUtil.canFilter(extract.type().asPrimitiveType(), column.type())) {
        return ROWS_MIGHT_MATCH;
      }

      if (pred.isSetPredicate()) {
        return evalExtractSet(pred, extract, column);
      } else if (pred.isLiteralPredicate()) {
        return evalExtractLiteral(pred, extract, column);
      }

      return ROWS_MIGHT_MATCH;
    }

    /**
     * Resolve the statistics of the column that stores shredded values for a variant path.
     *
     * @return the column, or null if the path is not shredded or its statistics are not complete
     */
    private ShreddedColumn shreddedColumn(BoundExtract<?> extract) {
      Types.NestedField variantColumn = schema.findField(extract.ref().fieldId());
      if (variantColumn == null || !variantColumn.type().isVariantType()) {
        return null;
      }

      String parquetField = parquetName(extract.ref().fieldId());
      if (parquetField == null) {
        return null;
      }

      ParquetVariantUtil.ShreddedField field =
          ParquetVariantUtil.shreddedField(parquetSchema, parquetField, extract.names());
      if (field == null) {
        return null;
      }

      // if some rows have an unshredded value for the field, the typed_value stats are incomplete
      if (!isAllNull(field.valueColumn())) {
        return null;
      }

      ColumnChunkMetaData column = columnsByPath.get(field.typedValueColumn());
      if (column == null) {
        return null;
      }

      Statistics<?> colStats = column.getStatistics();
      if (colStats == null || colStats.isEmpty()) {
        return null;
      }

      PrimitiveType type =
          parquetSchema.getType(field.typedValueColumn().toArray()).asPrimitiveType();
      return new ShreddedColumn(colStats, column.getValueCount(), type, extract.type());
    }

    /**
     * Evaluate a null predicate on a shredded column.
     *
     * @return the result, or null if the predicate is not a null predicate
     */
    private <T> Boolean evalExtractNullPredicate(BoundPredicate<T> pred, ShreddedColumn column) {
      switch (pred.op()) {
        case IS_NULL:
          // if no shredded value is null, the extracted value is never null
          return (column.stats().isNumNullsSet() && (column.stats().getNumNulls() == 0))
              ? ROWS_CANNOT_MATCH
              : ROWS_MIGHT_MATCH;
        case NOT_NULL:
          return allNulls(column.stats(), column.valueCount())
              ? ROWS_CANNOT_MATCH
              : ROWS_MIGHT_MATCH;
        default:
          return null;
      }
    }

    private boolean isAllNull(ColumnPath path) {
      ColumnChunkMetaData column = columnsByPath.get(path);
      if (column == null) {
        // the column is not in the file, so no row stores an unshredded value
        return true;
      }

      Statistics<?> colStats = column.getStatistics();
      return colStats != null
          && colStats.isNumNullsSet()
          && (colStats.getNumNulls() == column.getValueCount());
    }

    private String parquetName(int fieldId) {
      for (org.apache.parquet.schema.Type field : parquetSchema.getFields()) {
        if (field.getId() != null && field.getId().intValue() == fieldId) {
          return field.getName();
        }
      }

      Types.NestedField field = schema.findField(fieldId);
      return field != null ? field.name() : null;
    }

    private <T> boolean evalExtractLiteral(
        BoundPredicate<T> pred, BoundExtract<T> extract, ShreddedColumn column) {
      Comparator<T> comparator = extract.comparator();
      Literal<T> lit = pred.asLiteralPredicate().literal();

      T lower = lowerBound(column);
      T upper = upperBound(column);

      switch (pred.op()) {
        case LT:
          return comparator.compare(lower, lit.value()) >= 0 ? ROWS_CANNOT_MATCH : ROWS_MIGHT_MATCH;
        case LT_EQ:
          return comparator.compare(lower, lit.value()) > 0 ? ROWS_CANNOT_MATCH : ROWS_MIGHT_MATCH;
        case GT:
          return comparator.compare(upper, lit.value()) <= 0 ? ROWS_CANNOT_MATCH : ROWS_MIGHT_MATCH;
        case GT_EQ:
          return comparator.compare(upper, lit.value()) < 0 ? ROWS_CANNOT_MATCH : ROWS_MIGHT_MATCH;
        case EQ:
          return ((comparator.compare(lower, lit.value()) > 0)
                  || (comparator.compare(upper, lit.value()) < 0))
              ? ROWS_CANNOT_MATCH
              : ROWS_MIGHT_MATCH;
        default:
          // NOT_EQ cannot be answered with bounds because they are not necessarily values
          return ROWS_MIGHT_MATCH;
      }
    }

    private <T> boolean evalExtractSet(
        BoundPredicate<T> pred, BoundExtract<T> extract, ShreddedColumn column) {
      if (pred.op() != Expression.Operation.IN) {
        // NOT_IN cannot be answered with bounds because they are not necessarily values
        return ROWS_MIGHT_MATCH;
      }

      Set<T> literals = pred.asSetPredicate().literalSet();
      if (literals.size() > IN_PREDICATE_LIMIT) {
        // skip evaluating the predicate if the number of values is too big
        return ROWS_MIGHT_MATCH;
      }

      Comparator<T> comparator = extract.comparator();
      T lower = lowerBound(column);
      T upper = upperBound(column);

      boolean mightMatch =
          literals.stream()
              .anyMatch(
                  value ->
                      comparator.compare(lower, value) <= 0
                          && comparator.compare(upper, value) >= 0);

      return mightMatch ? ROWS_MIGHT_MATCH : ROWS_CANNOT_MATCH;
    }

    @SuppressWarnings("unchecked")
    private <T> T lowerBound(ShreddedColumn column) {
      return (T) converter(column).apply(column.stats().genericGetMin());
    }

    @SuppressWarnings("unchecked")
    private <T> T upperBound(ShreddedColumn column) {
      return (T) converter(column).apply(column.stats().genericGetMax());
    }

    private Function<Object, Object> converter(ShreddedColumn column) {
      return ParquetConversions.converterFromParquet(column.type(), column.extractType());
    }

    private static class ShreddedColumn {
      private final Statistics<?> stats;
      private final long valueCount;
      private final PrimitiveType type;
      private final Type extractType;

      private ShreddedColumn(
          Statistics<?> stats, long valueCount, PrimitiveType type, Type extractType) {
        this.stats = stats;
        this.valueCount = valueCount;
        this.type = type;
        this.extractType = extractType;
      }

      private Statistics<?> stats() {
        return stats;
      }

      private long valueCount() {
        return valueCount;
      }

      private PrimitiveType type() {
        return type;
      }

      private Type extractType() {
        return extractType;
      }
    }

    @Override
    public <T> Boolean isNull(BoundReference<T> ref) {
      // no need to check whether the field is required because binding evaluates that case
      // if the column has no null values, the expression cannot match
      int id = ref.fieldId();

      Long valueCount = valueCounts.get(id);
      if (valueCount == null) {
        // the column is not present and is all nulls
        return ROWS_MIGHT_MATCH;
      }

      Statistics<?> colStats = stats.get(id);
      if (colStats != null && !colStats.isEmpty() && colStats.getNumNulls() == 0) {
        // there are stats and no values are null => all values are non-null
        return ROWS_CANNOT_MATCH;
      }

      return ROWS_MIGHT_MATCH;
    }

    @Override
    public <T> Boolean notNull(BoundReference<T> ref) {
      // no need to check whether the field is required because binding evaluates that case
      // if the column has no non-null values, the expression cannot match
      int id = ref.fieldId();

      // When filtering nested types or variant types, notNull() is an implicit filter passed
      // even though complex filters aren't pushed down in Parquet. Leave these type filters
      // to be evaluated post scan.
      if (isNestedOrVariantType(id)) {
        return ROWS_MIGHT_MATCH;
      }

      Long valueCount = valueCounts.get(id);
      if (valueCount == null) {
        // the column is not present and is all nulls
        return ROWS_CANNOT_MATCH;
      }

      Statistics<?> colStats = stats.get(id);
      if (colStats != null && valueCount - colStats.getNumNulls() == 0) {
        // (num nulls == value count) => all values are null => no non-null values
        return ROWS_CANNOT_MATCH;
      }

      return ROWS_MIGHT_MATCH;
    }

    @Override
    public <T> Boolean isNaN(BoundReference<T> ref) {
      int id = ref.fieldId();

      Long valueCount = valueCounts.get(id);
      if (valueCount == null) {
        // the column is not present and is all nulls
        return ROWS_CANNOT_MATCH;
      }

      Statistics<?> colStats = stats.get(id);
      if (colStats != null && valueCount - colStats.getNumNulls() == 0) {
        // (num nulls == value count) => all values are null => no nan values
        return ROWS_CANNOT_MATCH;
      }

      return ROWS_MIGHT_MATCH;
    }

    @Override
    public <T> Boolean notNaN(BoundReference<T> ref) {
      return ROWS_MIGHT_MATCH;
    }

    @Override
    public <T> Boolean lt(BoundReference<T> ref, Literal<T> lit) {
      int id = ref.fieldId();

      Long valueCount = valueCounts.get(id);
      if (valueCount == null) {
        // the column is not present and is all nulls
        return ROWS_CANNOT_MATCH;
      }

      Statistics<?> colStats = stats.get(id);
      if (colStats != null && !colStats.isEmpty()) {
        if (allNulls(colStats, valueCount)) {
          return ROWS_CANNOT_MATCH;
        }

        if (minMaxUndefined(colStats)) {
          return ROWS_MIGHT_MATCH;
        }

        T lower = min(colStats, id);
        int cmp = lit.comparator().compare(lower, lit.value());
        if (cmp >= 0) {
          return ROWS_CANNOT_MATCH;
        }
      }

      return ROWS_MIGHT_MATCH;
    }

    @Override
    public <T> Boolean ltEq(BoundReference<T> ref, Literal<T> lit) {
      int id = ref.fieldId();

      Long valueCount = valueCounts.get(id);
      if (valueCount == null) {
        // the column is not present and is all nulls
        return ROWS_CANNOT_MATCH;
      }

      Statistics<?> colStats = stats.get(id);
      if (colStats != null && !colStats.isEmpty()) {
        if (allNulls(colStats, valueCount)) {
          return ROWS_CANNOT_MATCH;
        }

        if (minMaxUndefined(colStats)) {
          return ROWS_MIGHT_MATCH;
        }

        T lower = min(colStats, id);
        int cmp = lit.comparator().compare(lower, lit.value());
        if (cmp > 0) {
          return ROWS_CANNOT_MATCH;
        }
      }

      return ROWS_MIGHT_MATCH;
    }

    @Override
    public <T> Boolean gt(BoundReference<T> ref, Literal<T> lit) {
      int id = ref.fieldId();

      Long valueCount = valueCounts.get(id);
      if (valueCount == null) {
        // the column is not present and is all nulls
        return ROWS_CANNOT_MATCH;
      }

      Statistics<?> colStats = stats.get(id);
      if (colStats != null && !colStats.isEmpty()) {
        if (allNulls(colStats, valueCount)) {
          return ROWS_CANNOT_MATCH;
        }

        if (minMaxUndefined(colStats)) {
          return ROWS_MIGHT_MATCH;
        }

        T upper = max(colStats, id);
        int cmp = lit.comparator().compare(upper, lit.value());
        if (cmp <= 0) {
          return ROWS_CANNOT_MATCH;
        }
      }

      return ROWS_MIGHT_MATCH;
    }

    @Override
    public <T> Boolean gtEq(BoundReference<T> ref, Literal<T> lit) {
      int id = ref.fieldId();

      Long valueCount = valueCounts.get(id);
      if (valueCount == null) {
        // the column is not present and is all nulls
        return ROWS_CANNOT_MATCH;
      }

      Statistics<?> colStats = stats.get(id);
      if (colStats != null && !colStats.isEmpty()) {
        if (allNulls(colStats, valueCount)) {
          return ROWS_CANNOT_MATCH;
        }

        if (minMaxUndefined(colStats)) {
          return ROWS_MIGHT_MATCH;
        }

        T upper = max(colStats, id);
        int cmp = lit.comparator().compare(upper, lit.value());
        if (cmp < 0) {
          return ROWS_CANNOT_MATCH;
        }
      }

      return ROWS_MIGHT_MATCH;
    }

    @Override
    public <T> Boolean eq(BoundReference<T> ref, Literal<T> lit) {
      int id = ref.fieldId();

      // Leave all nested column type and variant type filters to be
      // evaluated post scan.
      if (isNestedOrVariantType(id)) {
        return ROWS_MIGHT_MATCH;
      }

      Long valueCount = valueCounts.get(id);
      if (valueCount == null) {
        // the column is not present and is all nulls
        return ROWS_CANNOT_MATCH;
      }

      Statistics<?> colStats = stats.get(id);
      if (colStats != null && !colStats.isEmpty()) {
        if (allNulls(colStats, valueCount)) {
          return ROWS_CANNOT_MATCH;
        }

        if (minMaxUndefined(colStats)) {
          return ROWS_MIGHT_MATCH;
        }

        T lower = min(colStats, id);
        int cmp = lit.comparator().compare(lower, lit.value());
        if (cmp > 0) {
          return ROWS_CANNOT_MATCH;
        }

        T upper = max(colStats, id);
        cmp = lit.comparator().compare(upper, lit.value());
        if (cmp < 0) {
          return ROWS_CANNOT_MATCH;
        }
      }

      return ROWS_MIGHT_MATCH;
    }

    @Override
    public <T> Boolean notEq(BoundReference<T> ref, Literal<T> lit) {
      // because the bounds are not necessarily a min or max value, this cannot be answered using
      // them. notEq(col, X) with (X, Y) doesn't guarantee that X is a value in col.
      return ROWS_MIGHT_MATCH;
    }

    @Override
    public <T> Boolean in(BoundReference<T> ref, Set<T> literalSet) {
      int id = ref.fieldId();

      // Leave all nested column type and variant type filters to be
      // evaluated post scan.
      if (isNestedOrVariantType(id)) {
        return ROWS_MIGHT_MATCH;
      }

      Long valueCount = valueCounts.get(id);
      if (valueCount == null) {
        // the column is not present and is all nulls
        return ROWS_CANNOT_MATCH;
      }

      Statistics<?> colStats = stats.get(id);
      if (colStats != null && !colStats.isEmpty()) {
        if (allNulls(colStats, valueCount)) {
          return ROWS_CANNOT_MATCH;
        }

        if (minMaxUndefined(colStats)) {
          return ROWS_MIGHT_MATCH;
        }

        Collection<T> literals = literalSet;

        if (literals.size() > IN_PREDICATE_LIMIT) {
          // skip evaluating the predicate if the number of values is too big
          return ROWS_MIGHT_MATCH;
        }

        T lower = min(colStats, id);
        literals =
            literals.stream()
                .filter(v -> ref.comparator().compare(lower, v) <= 0)
                .collect(Collectors.toList());
        if (literals.isEmpty()) { // if all values are less than lower bound, rows cannot match.
          return ROWS_CANNOT_MATCH;
        }

        T upper = max(colStats, id);
        literals =
            literals.stream()
                .filter(v -> ref.comparator().compare(upper, v) >= 0)
                .collect(Collectors.toList());
        if (literals
            .isEmpty()) { // if all remaining values are greater than upper bound, rows cannot
          // match.
          return ROWS_CANNOT_MATCH;
        }
      }

      return ROWS_MIGHT_MATCH;
    }

    @Override
    public <T> Boolean notIn(BoundReference<T> ref, Set<T> literalSet) {
      // because the bounds are not necessarily a min or max value, this cannot be answered using
      // them. notIn(col, {X, ...}) with (X, Y) doesn't guarantee that X is a value in col.
      return ROWS_MIGHT_MATCH;
    }

    @Override
    public <T> Boolean startsWith(BoundReference<T> ref, Literal<T> lit) {
      int id = ref.fieldId();

      Long valueCount = valueCounts.get(id);
      if (valueCount == null) {
        // the column is not present and is all nulls
        return ROWS_CANNOT_MATCH;
      }

      @SuppressWarnings("unchecked")
      Statistics<Binary> colStats = (Statistics<Binary>) stats.get(id);
      if (colStats != null && !colStats.isEmpty()) {
        if (allNulls(colStats, valueCount)) {
          return ROWS_CANNOT_MATCH;
        }

        if (minMaxUndefined(colStats)) {
          return ROWS_MIGHT_MATCH;
        }

        ByteBuffer prefixAsBytes = lit.toByteBuffer();

        Comparator<ByteBuffer> comparator = Comparators.unsignedBytes();

        Binary lower = colStats.genericGetMin();
        // truncate lower bound so that its length in bytes is not greater than the length of prefix
        int lowerLength = Math.min(prefixAsBytes.remaining(), lower.length());
        int lowerCmp =
            comparator.compare(
                BinaryUtil.truncateBinary(lower.toByteBuffer(), lowerLength), prefixAsBytes);
        if (lowerCmp > 0) {
          return ROWS_CANNOT_MATCH;
        }

        Binary upper = colStats.genericGetMax();
        // truncate upper bound so that its length in bytes is not greater than the length of prefix
        int upperLength = Math.min(prefixAsBytes.remaining(), upper.length());
        int upperCmp =
            comparator.compare(
                BinaryUtil.truncateBinary(upper.toByteBuffer(), upperLength), prefixAsBytes);
        if (upperCmp < 0) {
          return ROWS_CANNOT_MATCH;
        }
      }

      return ROWS_MIGHT_MATCH;
    }

    @Override
    public <T> Boolean notStartsWith(BoundReference<T> ref, Literal<T> lit) {
      int id = ref.fieldId();
      Long valueCount = valueCounts.get(id);

      if (valueCount == null) {
        // the column is not present and is all nulls
        return ROWS_MIGHT_MATCH;
      }

      @SuppressWarnings("unchecked")
      Statistics<Binary> colStats = (Statistics<Binary>) stats.get(id);
      if (colStats != null && !colStats.isEmpty()) {
        if (mayContainNull(colStats)) {
          return ROWS_MIGHT_MATCH;
        }

        if (minMaxUndefined(colStats)) {
          return ROWS_MIGHT_MATCH;
        }

        Binary lower = colStats.genericGetMin();
        Binary upper = colStats.genericGetMax();

        // notStartsWith will match unless all values must start with the prefix. this happens when
        // the lower and upper
        // bounds both start with the prefix.
        if (lower != null && upper != null) {
          ByteBuffer prefix = lit.toByteBuffer();
          Comparator<ByteBuffer> comparator = Comparators.unsignedBytes();

          // if lower is shorter than the prefix, it can't start with the prefix
          if (lower.length() < prefix.remaining()) {
            return ROWS_MIGHT_MATCH;
          }

          // truncate lower bound to the prefix and check for equality
          int cmp =
              comparator.compare(
                  BinaryUtil.truncateBinary(lower.toByteBuffer(), prefix.remaining()), prefix);
          if (cmp == 0) {
            // the lower bound starts with the prefix; check the upper bound
            // if upper is shorter than the prefix, it can't start with the prefix
            if (upper.length() < prefix.remaining()) {
              return ROWS_MIGHT_MATCH;
            }

            // truncate upper bound so that its length in bytes is not greater than the length of
            // prefix
            cmp =
                comparator.compare(
                    BinaryUtil.truncateBinary(upper.toByteBuffer(), prefix.remaining()), prefix);
            if (cmp == 0) {
              // both bounds match the prefix, so all rows must match the prefix and none do not
              // match
              return ROWS_CANNOT_MATCH;
            }
          }
        }
      }

      return ROWS_MIGHT_MATCH;
    }

    @SuppressWarnings("unchecked")
    private <T> T min(Statistics<?> statistics, int id) {
      return (T) conversions.get(id).apply(statistics.genericGetMin());
    }

    @SuppressWarnings("unchecked")
    private <T> T max(Statistics<?> statistics, int id) {
      return (T) conversions.get(id).apply(statistics.genericGetMax());
    }

    @Override
    public <T> Boolean handleNonReference(Bound<T> term) {
      return ROWS_MIGHT_MATCH;
    }

    private boolean isNestedOrVariantType(int id) {
      Type type = schema.findType(id);
      return type instanceof Type.NestedType || type.isVariantType();
    }
  }

  /**
   * Older versions of Parquet statistics which may have a null count but undefined min and max
   * statistics. This is similar to the current behavior when NaN values are present.
   *
   * <p>This is specifically for 1.5.0-CDH Parquet builds and later which contain the different
   * unusual hasNonNull behavior. OSS Parquet builds are not effected because PARQUET-251 prohibits
   * the reading of these statistics from versions of Parquet earlier than 1.8.0.
   *
   * @param statistics Statistics to check
   * @return true if min and max statistics are null
   */
  static boolean nullMinMax(Statistics statistics) {
    return statistics.getMaxBytes() == null || statistics.getMinBytes() == null;
  }

  /**
   * The internal logic of Parquet-MR says that if numNulls is set but hasNonNull value is false,
   * then the min/max of the column are undefined.
   */
  static boolean minMaxUndefined(Statistics statistics) {
    return (statistics.isNumNullsSet() && !statistics.hasNonNullValue()) || nullMinMax(statistics);
  }

  static boolean allNulls(Statistics statistics, long valueCount) {
    return statistics.isNumNullsSet() && valueCount == statistics.getNumNulls();
  }

  private static boolean mayContainNull(Statistics statistics) {
    return !statistics.isNumNullsSet() || statistics.getNumNulls() > 0;
  }
}
