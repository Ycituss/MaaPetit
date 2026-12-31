import { describe, expect, it } from 'vitest';
import type { Instance, OptionDefinition, ProjectInterface } from '@/types/interface';
import {
  buildTabConfigExportText,
  importTabConfigFromText,
  materializeImportedTabTasks,
} from '@/features/tasks/tabExportImport';

const privacyOptions: Record<string, OptionDefinition> = {
  ShopItemScan_PublishIdentity: {
    type: 'input',
    inputs: [
      { name: 'author_name', default: '' },
      { name: 'star_code', default: '', password: true },
      { name: 'author_uid', default: '' },
    ],
  },
  StartGameProgram: {
    type: 'input',
    inputs: [{ name: 'path', default: '', input_type: 'file' }],
  },
  StartGameTimeout: {
    type: 'input',
    inputs: [{ name: 'seconds', default: '900', pipeline_type: 'int' }],
  },
  AutoCook_MiracleFeastScreenshotDir: {
    type: 'input',
    inputs: [{ name: 'directory', default: '', input_type: 'directory' }],
  },
  CoastalFishing_RadiantScreenshotDir: {
    type: 'input',
    inputs: [{ name: 'directory', default: '', input_type: 'directory' }],
  },
  FlatMapDir: {
    type: 'input',
    // 运行时 JSON 中存在 folder 类型，按字段类型字符串兼容过滤
    inputs: [{ name: 'path', default: '', input_type: 'folder' as unknown as 'directory' }],
  },
  GameCacheRoot: {
    type: 'input',
    inputs: [{ name: 'path', default: '', input_type: 'folder' as unknown as 'directory' }],
  },
  Redeem_Codes: {
    type: 'input',
    inputs: [{ name: 'codes', default: '' }],
  },
  MapLocate_TargetName: {
    type: 'input',
    inputs: [{ name: 'target_name', default: '' }],
  },
  MacGacha: {
    type: 'input',
    inputs: [
      { name: 'app', default: '/Applications/MacGacha.app' },
      { name: 'game_id', default: '' },
      { name: 'data_dir', default: '' },
    ],
  },
};

const testInterface: ProjectInterface = {
  interface_version: 2,
  name: 'Obsyc',
  controller: [{ name: 'petit_windows', type: 'Win32' }],
  resource: [{ name: 'default', path: ['./resource'] }],
  task: [
    {
      name: 'start_game',
      entry: 'Obsyc_StartGame',
      option: ['StartGameProgram', 'StartGameTimeout'],
    },
    {
      name: 'shop_item_scan',
      entry: 'Obsyc_ShopItemScan',
      option: ['ShopItemScan_PublishIdentity'],
    },
    {
      name: 'redeem_codes',
      entry: 'Obsyc_RedeemCodes',
      option: ['Redeem_Codes'],
    },
  ],
  option: privacyOptions,
};

describe('tab share privacy filtering', () => {
  it('strips personal identity, redeem codes, and local filesystem paths from share links', async () => {
    const instance: Instance = {
      id: 'inst-privacy',
      name: '日常流',
      controllerName: 'petit_windows',
      resourceName: 'default',
      isRunning: false,
      selectedTasks: [
        {
          id: 't-start',
          taskName: 'start_game',
          enabled: true,
          expanded: false,
          optionValues: {
            StartGameProgram: {
              type: 'input',
              values: { path: 'C:\\Users\\AlicePrivate\\AppData\\Local\\HYP\\launcher.exe' },
            },
            StartGameTimeout: {
              type: 'input',
              values: { seconds: '300' },
            },
          },
        },
        {
          id: 't-shop',
          taskName: 'shop_item_scan',
          enabled: true,
          expanded: false,
          optionValues: {
            ShopItemScan_PublishIdentity: {
              type: 'input',
              values: {
                author_name: 'SecretNickname',
                star_code: 'AB12CD34',
                author_uid: '987654321',
              },
              encryptedValues: {
                star_code: 'enc:v2:opaque_secret',
              },
            },
          },
        },
        {
          id: 't-redeem',
          taskName: 'redeem_codes',
          enabled: true,
          expanded: false,
          optionValues: {
            Redeem_Codes: {
              type: 'input',
              values: { codes: 'PERSONAL-GIFT-CODE-999' },
            },
            AutoCook_MiracleFeastScreenshotDir: {
              type: 'input',
              values: { directory: 'C:\\Users\\AlicePrivate\\Pictures\\feast' },
            },
            CoastalFishing_RadiantScreenshotDir: {
              type: 'input',
              values: { directory: 'D:\\PrivateShots\\fish' },
            },
            FlatMapDir: {
              type: 'input',
              values: { path: 'C:\\Users\\AlicePrivate\\flat_map' },
            },
            GameCacheRoot: {
              type: 'input',
              values: { path: 'C:\\Users\\AlicePrivate\\AppData\\LocalLow\\miHoYo\\game' },
            },
            MapLocate_TargetName: {
              type: 'input',
              values: { target_name: 'MyPrivateCharacter' },
            },
            MacGacha: {
              type: 'input',
              values: {
                app: '/Users/alice/Applications/MacGacha.app',
                game_id: 'petit-planet-cn',
                data_dir: '/Users/alice/Library/Application Support/MacGacha',
              },
            },
          },
        },
      ],
    };

    const exported = await buildTabConfigExportText(
      instance,
      'Obsyc',
      undefined,
      undefined,
      privacyOptions,
    );
    const { payload } = await importTabConfigFromText('Obsyc', exported);
    const serialized = JSON.stringify(payload);

    for (const secret of [
      'AlicePrivate',
      'launcher.exe',
      'SecretNickname',
      'AB12CD34',
      '987654321',
      'enc:v2:opaque_secret',
      'encryptedValues',
      'PERSONAL-GIFT-CODE-999',
      'PrivateShots',
      'flat_map',
      'LocalLow',
      'MyPrivateCharacter',
      '/Users/alice',
    ]) {
      expect(serialized).not.toContain(secret);
    }

    // Safe non-personal options remain preserved.
    expect(payload.selectedTasks[0].optionValues.StartGameTimeout).toEqual({
      type: 'input',
      values: { seconds: '300' },
    });
    expect(payload.selectedTasks[2].optionValues.MacGacha).toEqual({
      type: 'input',
      values: { game_id: 'petit-planet-cn' },
    });

    // Materializing the imported share initializes omitted options cleanly to empty defaults.
    const { tasks } = materializeImportedTabTasks(payload.selectedTasks, testInterface, 'Obsyc');
    expect(tasks[0].optionValues.StartGameProgram).toEqual({
      type: 'input',
      values: { path: '' },
    });
    expect(tasks[0].optionValues.StartGameTimeout).toEqual({
      type: 'input',
      values: { seconds: '300' },
    });
    expect(tasks[1].optionValues.ShopItemScan_PublishIdentity).toEqual({
      type: 'input',
      values: { author_name: '', star_code: '', author_uid: '' },
    });
    expect(tasks[2].optionValues.Redeem_Codes).toEqual({
      type: 'input',
      values: { codes: '' },
    });
  });
});
