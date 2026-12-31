/**
 * The shopping list and its reminders on this device. Nobody is told when the list cannot be saved: it goes on for as long as the page is
 * open. Whoever changes a reminder is told whether it was, and says so.
 */
import { useMemo } from 'react';
import { create } from 'zustand';
import { createDeviceRecord, createWorkingCopy, listOf, useDeviceRecord } from '@/records/device';
import { randomUUID } from '@/utils/randomUUID';
import { eachItemOnce, listedItems, readShoppingItem, withQuantity, type ShoppingItem } from './shoppingList';
import { keptName } from './shoppingNames';
import { eachReminderOnce, markedSent, readReminder, refusedReminder, settledReminders, withoutItem, type ShoppingReminder } from './shoppingReminders';

const items = listOf(readShoppingItem);
// It was a list of favorites once, and kept its key
const list = createDeviceRecord<readonly ShoppingItem[]>('obsyc.aggregator.favorites', { ...items, read: (stored) => eachItemOnce(items.read(stored)) }, null);

const entries = listOf(readReminder);
const reminders = createDeviceRecord<readonly ShoppingReminder[]>('obsyc.aggregator.itemSubscriptions', { ...entries, read: (stored) => eachReminderOnce(entries.read(stored)) }, null);

const useSavedList = create<{ items: readonly ShoppingItem[] }>(() => ({ items: list.read() }));
const saved = createWorkingCopy(list, (now) => useSavedList.setState({ items: now }));

/** The list on a page: what was put there, and what has a reminder */
export function useShoppingList(): readonly ShoppingItem[] {
  const listed = useSavedList((state) => state.items);
  const reminded = useShoppingReminders();
  return useMemo(() => listedItems(listed, reminded), [listed, reminded]);
}

/** So many of this thing are wanted. A new one is put first, or nowhere when the list is full */
export const setShoppingQuantity = (product: Omit<ShoppingItem, 'quantity'>, quantity: number): void =>
  saved.change((now) => withQuantity(listedItems(now, reminders.read()), product, quantity));

/** Takes a thing off the list, and its reminders with it. Without effect, and false, when the reminders could not be taken away */
export function removeShoppingItem(itemName: string): boolean {
  const before = reminders.read();
  if (withoutItem(before, itemName).length !== before.length && !reminders.change((now) => withoutItem(now, itemName))) return false;
  setShoppingQuantity({ itemName }, 0);
  return true;
}

export const useShoppingReminders = (): readonly ShoppingReminder[] => useDeviceRecord(reminders);
export const readShoppingReminders = reminders.read;

/** Reminds of this thing at that time. Says what stands against it, and `unsaved` when it could not be kept: then there is none */
export function addShoppingReminder(itemName: string, remindAt: number): 'added' | 'duplicate' | 'invalid' | 'limit' | 'unsaved' {
  const refused = refusedReminder(reminders.read(), itemName, remindAt);
  if (refused) return refused;
  return reminders.change((now) => [{ id: randomUUID(), itemName: keptName(itemName), remindAt }, ...now]) ? 'added' : 'unsaved';
}

/** Takes one reminder away; false when it is still there. A thing that was on the list for its reminder alone stays there */
export function removeShoppingReminder(id: string): boolean {
  saved.change((now) => {
    const listed = listedItems(now, reminders.read());
    return listed.length === now.length ? now : listed;
  });
  return reminders.change((now) => now.filter((reminder) => reminder.id !== id));
}

/**
 * Notes that these go out with this message, before they do. Gives back how to note whether it was taken, which is false when that could not
 * be saved, and null when it must not go out: the player has changed one of them meanwhile, or the note could not be saved.
 */
export function markRemindersSent(due: readonly ShoppingReminder[], requestId: string, now: number): ((taken: boolean) => boolean) | null {
  const marked = markedSent(reminders.read(), due, requestId, now);
  if (!marked || !reminders.change(() => marked)) return null;
  return (taken) => reminders.change((later) => settledReminders(later, requestId, taken));
}
