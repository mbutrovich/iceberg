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

import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.BinaryOperator;
import org.apache.iceberg.Schema;
import org.apache.iceberg.relocated.com.google.common.base.Preconditions;
import org.apache.iceberg.relocated.com.google.common.collect.ImmutableMap;
import org.apache.iceberg.relocated.com.google.common.collect.Maps;
import org.apache.iceberg.types.Type;
import org.apache.iceberg.types.TypeUtil;
import org.apache.iceberg.types.Types;
import org.apache.parquet.column.ColumnDescriptor;
import org.apache.parquet.hadoop.metadata.ColumnPath;
import org.apache.parquet.schema.GroupType;
import org.apache.parquet.schema.MessageType;
import org.apache.parquet.schema.PrimitiveType;

/**
 * Selects, for each projected struct that reads none of its columns, a column nested under it that
 * is read only for its definition levels, which show whether the struct is null.
 */
class PresenceSelector extends TypeWithSchemaVisitor<PresenceSelector.CandidateField> {
  // prefer a leaf with an id over a variant's metadata, then a leaf under fewer lists and maps
  private static final BinaryOperator<ColumnDescriptor> CHEAPER =
      BinaryOperator.minBy(
          Comparator.nullsLast(
              Comparator.comparing(
                      (ColumnDescriptor column) -> column.getPrimitiveType().getId() == null)
                  .thenComparingInt(ColumnDescriptor::getMaxRepetitionLevel)));

  /** Whether a field is already read, else the cheapest column under it showing if it is null. */
  record CandidateField(boolean isRead, ColumnDescriptor column) {}

  private final MessageType fileSchema;
  private final Set<Integer> selectedIds;
  private final Map<ColumnPath, ColumnDescriptor> presenceColumns = Maps.newHashMap();

  private PresenceSelector(MessageType fileSchema, Set<Integer> selectedIds) {
    this.fileSchema = fileSchema;
    this.selectedIds = selectedIds;
  }

  static Map<ColumnPath, ColumnDescriptor> select(MessageType fileSchema, Schema expectedSchema) {
    PresenceSelector selector =
        new PresenceSelector(fileSchema, TypeUtil.getProjectedIds(expectedSchema));
    TypeWithSchemaVisitor.visit(expectedSchema.asStruct(), fileSchema, selector);
    return selector.presenceColumns;
  }

  static Map<ColumnPath, ColumnDescriptor> select(
      MessageType fileSchema, String[] structPath, List<Types.NestedField> expectedFields) {
    if (fileSchema.getMaxDefinitionLevel(structPath) <= 0) {
      return ImmutableMap.of();
    }

    Types.StructType struct = Types.StructType.of(expectedFields);
    PresenceSelector selector = new PresenceSelector(fileSchema, TypeUtil.getProjectedIds(struct));
    for (String name : structPath) {
      selector.fieldNames.push(name);
    }

    TypeWithSchemaVisitor.visit(struct, fileSchema.getType(structPath), selector);
    return selector.presenceColumns;
  }

  @Override
  public CandidateField struct(
      Types.StructType expected, GroupType struct, List<CandidateField> fields) {
    if (expected == null && isUnannotatedVariant(struct)) {
      return new CandidateField(false, metadata(struct));
    }

    boolean isRead = isAnyRead(fields);
    ColumnDescriptor column = cheapestColumn(fields);
    String[] path = currentPath();
    if (expected == null || isRead || fileSchema.getMaxDefinitionLevel(path) <= 0) {
      return new CandidateField(isRead, column);
    }

    Preconditions.checkState(
        column != null
            || expected.fields().stream().noneMatch(field -> field.initialDefault() != null),
        "Cannot apply initial default, no leaf column tracks whether struct at %s is present",
        Arrays.toString(path));
    if (column == null) {
      return new CandidateField(false, null);
    }

    presenceColumns.put(ColumnPath.get(path), column);
    return new CandidateField(true, column);
  }

  @Override
  public CandidateField list(Types.ListType expected, GroupType list, CandidateField element) {
    return element;
  }

  @Override
  public CandidateField map(
      Types.MapType expected, GroupType map, CandidateField key, CandidateField value) {
    // a map's key or value can be pruned, and both are kept when either is a presence column
    List<CandidateField> entry = Arrays.asList(key, value);
    return new CandidateField(isAnyRead(entry), cheapestColumn(entry));
  }

  @Override
  public CandidateField variant(
      Types.VariantType expected, GroupType variant, CandidateField result) {
    // a variant's leaves have no ids, so its group's id shows whether they are read
    return new CandidateField(expected != null && isSelected(variant), metadata(variant));
  }

  @Override
  public CandidateField primitive(Type.PrimitiveType expected, PrimitiveType primitive) {
    // the readers match a column by its id, so a leaf without one cannot be a presence column
    ColumnDescriptor column =
        primitive.getId() != null ? fileSchema.getColumnDescription(currentPath()) : null;
    return new CandidateField(expected != null && isSelected(primitive), column);
  }

  private boolean isSelected(org.apache.parquet.schema.Type type) {
    return type.getId() != null && selectedIds.contains(type.getId().intValue());
  }

  private ColumnDescriptor metadata(GroupType variant) {
    return variant.getId() != null
            && variant.containsField(ParquetVariantVisitor.METADATA)
            && variant.getType(ParquetVariantVisitor.METADATA).isPrimitive()
        ? fileSchema.getColumnDescription(path(ParquetVariantVisitor.METADATA))
        : null;
  }

  private static boolean isAnyRead(List<CandidateField> candidates) {
    return candidates.stream().anyMatch(candidate -> candidate != null && candidate.isRead());
  }

  private static ColumnDescriptor cheapestColumn(List<CandidateField> candidates) {
    ColumnDescriptor cheapest = null;
    for (CandidateField candidate : candidates) {
      if (candidate != null) {
        cheapest = CHEAPER.apply(cheapest, candidate.column());
      }
    }

    return cheapest;
  }

  /**
   * Returns whether a group is a variant written without the VARIANT annotation, as Iceberg 1.9
   * did. The spec requires an id on a variant's group and forbids ids on its metadata and value.
   */
  private boolean isUnannotatedVariant(GroupType group) {
    return metadata(group) != null
        && (group.containsField(ParquetVariantVisitor.VALUE)
            || group.containsField(ParquetVariantVisitor.TYPED_VALUE));
  }
}
