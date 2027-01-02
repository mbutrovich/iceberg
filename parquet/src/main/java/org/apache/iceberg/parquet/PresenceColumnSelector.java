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
 * Selects presence columns, the leaves whose definition levels show whether the containing struct
 * value is null.
 *
 * <p>When the projection includes no column nested in a struct, this keeps one nested leaf as its
 * presence column. That keeps a null struct correctly surfaced as null, since a field added with an
 * {@code initial-default} takes its default only where its parent struct is present.
 */
class PresenceColumnSelector extends TypeWithSchemaVisitor<PresenceColumnSelector.ValuePresence> {
  private static final BinaryOperator<ColumnDescriptor> PREFERRED_COLUMN =
      BinaryOperator.minBy(
          Comparator.nullsLast(
              Comparator.comparing(
                      (ColumnDescriptor column) -> column.getPrimitiveType().getId() == null)
                  .thenComparingInt(ColumnDescriptor::getMaxRepetitionLevel)));

  /** Whether a value's presence in each row can be read from the file. */
  sealed interface ValuePresence permits Known, Knowable, Unknowable {}

  /** A column nested in the value is already read. */
  enum Known implements ValuePresence {
    INSTANCE
  }

  /** Reading this column would tell whether the value is present. */
  record Knowable(ColumnDescriptor column) implements ValuePresence {}

  /** No column nested in the value can tell whether it is present. */
  enum Unknowable implements ValuePresence {
    INSTANCE
  }

  private final MessageType fileSchema;
  private final Set<Integer> selectedIds;
  private final Map<ColumnPath, ColumnDescriptor> presenceColumns = Maps.newHashMap();

  private PresenceColumnSelector(MessageType fileSchema, Set<Integer> selectedIds) {
    this.fileSchema = fileSchema;
    this.selectedIds = selectedIds;
  }

  static Map<ColumnPath, ColumnDescriptor> selectColumns(
      MessageType fileSchema, Schema expectedSchema) {
    PresenceColumnSelector selector =
        new PresenceColumnSelector(fileSchema, TypeUtil.getProjectedIds(expectedSchema));
    TypeWithSchemaVisitor.visit(expectedSchema.asStruct(), fileSchema, selector);
    return selector.presenceColumns;
  }

  static Map<ColumnPath, ColumnDescriptor> selectColumns(
      MessageType fileSchema, String[] structPath, List<Types.NestedField> expectedFields) {
    if (fileSchema.getMaxDefinitionLevel(structPath) <= 0) {
      return ImmutableMap.of();
    }

    Types.StructType struct = Types.StructType.of(expectedFields);
    PresenceColumnSelector selector =
        new PresenceColumnSelector(fileSchema, TypeUtil.getProjectedIds(struct));
    for (String name : structPath) {
      selector.fieldNames.push(name);
    }

    TypeWithSchemaVisitor.visit(struct, fileSchema.getType(structPath), selector);
    return selector.presenceColumns;
  }

  @Override
  public ValuePresence struct(
      Types.StructType expected, GroupType struct, List<ValuePresence> fields) {
    if (expected == null && isUnannotatedVariant(struct)) {
      return new Knowable(metadata(struct));
    }

    ValuePresence presence = presenceOf(fields);
    String[] path = currentPath();
    if (expected == null
        || presence == Known.INSTANCE
        || fileSchema.getMaxDefinitionLevel(path) <= 0) {
      return presence;
    }

    if (presence instanceof Knowable knowable) {
      presenceColumns.put(ColumnPath.get(path), knowable.column());
      return Known.INSTANCE;
    }

    Preconditions.checkState(
        expected.fields().stream().noneMatch(field -> field.initialDefault() != null),
        "Cannot apply initial default, no leaf column tracks whether struct at %s is present",
        Arrays.toString(path));
    return presence;
  }

  @Override
  public ValuePresence list(Types.ListType expected, GroupType list, ValuePresence element) {
    return element;
  }

  @Override
  public ValuePresence map(
      Types.MapType expected, GroupType map, ValuePresence key, ValuePresence value) {
    // pruning keeps both a map's key and value when either is a presence column
    return presenceOf(
        List.of(
            key != null ? key : Unknowable.INSTANCE, value != null ? value : Unknowable.INSTANCE));
  }

  @Override
  public ValuePresence variant(
      Types.VariantType expected, GroupType variant, ValuePresence result) {
    // a variant's leaves have no ids, so its group's id shows whether they are read
    if (expected != null && isSelected(variant)) {
      return Known.INSTANCE;
    }

    ColumnDescriptor metadata = metadata(variant);
    return metadata != null ? new Knowable(metadata) : Unknowable.INSTANCE;
  }

  @Override
  public ValuePresence primitive(Type.PrimitiveType expected, PrimitiveType primitive) {
    if (expected != null && isSelected(primitive)) {
      return Known.INSTANCE;
    }

    // the readers match a column by its id, so a leaf without one cannot be a presence column
    return primitive.getId() != null
        ? new Knowable(fileSchema.getColumnDescription(currentPath()))
        : Unknowable.INSTANCE;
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

  private static ValuePresence presenceOf(List<ValuePresence> presences) {
    ColumnDescriptor column = null;
    for (ValuePresence presence : presences) {
      if (presence == Known.INSTANCE) {
        return Known.INSTANCE;
      } else if (presence instanceof Knowable knowable) {
        column = PREFERRED_COLUMN.apply(column, knowable.column());
      }
    }

    return column != null ? new Knowable(column) : Unknowable.INSTANCE;
  }

  private boolean isUnannotatedVariant(GroupType group) {
    // the spec requires an id on a variant's group and forbids ids on its metadata and value
    return metadata(group) != null
        && (group.containsField(ParquetVariantVisitor.VALUE)
            || group.containsField(ParquetVariantVisitor.TYPED_VALUE));
  }
}
